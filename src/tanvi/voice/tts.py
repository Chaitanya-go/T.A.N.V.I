import asyncio
import ctypes
import os
import queue
import re
import tempfile
import threading
import time
from tanvi.utils.logger import get_logger

try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

try:
    from google.cloud import texttospeech
    from google.oauth2 import service_account
    HAS_GCP_TTS = True
except ImportError:
    HAS_GCP_TTS = False

logger = get_logger("TTS")


def playback_timeout(duration_s: float, text: str) -> float:
    """
    How long to let one audio clip play before giving up on a stuck player.
    Uses the clip's real length when known (plus a margin); otherwise ~12 characters per second.
    """
    if duration_s and duration_s > 0:
        return duration_s + 2.5
    return max(5.0, len(text or "") / 12.0 + 4.0)


def split_speech_chunks(text: str, max_len: int = 320):
    """Splits long speech into natural sentence/clause chunks instead of truncating text."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= max_len:
        return [clean]

    chunks = []
    remaining = clean
    while len(remaining) > max_len:
        window = remaining[:max_len]
        split_at = -1
        for sep in (". ", "! ", "? ", "; ", ", ", " "):
            idx = window.rfind(sep)
            if idx >= max_len // 3:
                split_at = idx + len(sep)
                break
        if split_at <= 0:
            split_at = max_len
        part = remaining[:split_at].strip()
        if part:
            chunks.append(part)
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class TextToSpeech:
    """
    Pipelined Neural TTS Engine:
    - Synthesis worker pre-generates sentence N+1 while Playback worker plays sentence N.
    - Splits long responses cleanly into chunks rather than silently truncating at 350 chars.
    - Thread-safe state locking + turn-epoch IDs to eliminate speak()/interrupt() races.
    """

    def __init__(self, provider="edge_tts", voice="en-US-AvaNeural", speed=1.05, credentials_file="config/gcp_credentials.json", **kwargs):
        self.provider = provider.lower()
        self.voice = voice
        self.speed = speed
        self.credentials_file = credentials_file

        rate_diff = int((speed - 1.0) * 100)
        self.rate_str = f"+{rate_diff}%" if rate_diff >= 0 else f"{rate_diff}%"

        self.gcp_client = None
        if self.provider == "gcp":
            if not HAS_GCP_TTS:
                logger.warning("google-cloud-texttospeech package not found. Falling back to Edge-TTS.")
                self.provider = "edge_tts"
            elif os.path.exists(self.credentials_file):
                try:
                    creds = service_account.Credentials.from_service_account_file(self.credentials_file)
                    self.gcp_client = texttospeech.TextToSpeechClient(credentials=creds)
                    logger.info(f"GCP Cloud Text-to-Speech initialized (Voice: {self.voice}).")
                except Exception as e:
                    logger.error(f"Failed to load GCP credentials: {e}. Falling back to Edge-TTS.")
                    self.provider = "edge_tts"
            else:
                logger.warning(f"GCP credentials file '{self.credentials_file}' not found. Falling back to Edge-TTS ({self.voice}).")
                self.provider = "edge_tts"
                if any(k in self.voice for k in ("Journey", "Studio", "Neural2")):
                    self.voice = "en-US-AvaNeural"

        if self.provider == "edge_tts":
            logger.info(f"Neural TTS initialized (Voice: {self.voice}).")

        self.audio_queue = queue.Queue()
        self.ready_queue = queue.Queue(maxsize=4)
        self._state_lock = threading.Lock()
        self.stop_requested = threading.Event()
        self._turn_epoch = 0

        self.is_busy = False
        self.is_playing = False
        self.current_alias = None
        self.current_sentence = None
        self.spoken_sentences = []

        self.synth_thread = threading.Thread(target=self._synth_worker, daemon=True)
        self.play_thread = threading.Thread(target=self._play_worker, daemon=True)
        self.synth_thread.start()
        self.play_thread.start()

    @property
    def is_active(self) -> bool:
        with self._state_lock:
            return (
                self.is_busy
                or self.is_playing
                or not self.audio_queue.empty()
                or not self.ready_queue.empty()
            )

    def reset_turn_tracking(self):
        with self._state_lock:
            self._turn_epoch += 1
            self.stop_requested.clear()
            self.spoken_sentences = []
            self.current_sentence = None
            self.is_playing = False
            self.is_busy = False
        self._ensure_workers()

    def _ensure_workers(self):
        if not self.synth_thread.is_alive():
            self.synth_thread = threading.Thread(target=self._synth_worker, daemon=True)
            self.synth_thread.start()
        if not self.play_thread.is_alive():
            self.play_thread = threading.Thread(target=self._play_worker, daemon=True)
            self.play_thread.start()

    def _drain_queues(self):
        unspoken = []
        while not self.ready_queue.empty():
            try:
                item = self.ready_queue.get_nowait()
                if isinstance(item, dict):
                    if item.get("text"):
                        unspoken.append(item["text"])
                    if item.get("file") and os.path.exists(item["file"]):
                        try:
                            os.remove(item["file"])
                        except Exception:
                            pass
                try:
                    self.ready_queue.task_done()
                except ValueError:
                    pass
            except Exception:
                break

        while not self.audio_queue.empty():
            try:
                item = self.audio_queue.get_nowait()
                if isinstance(item, tuple) and len(item) == 2:
                    _, txt = item
                    if txt:
                        unspoken.append(txt)
                elif isinstance(item, str) and item:
                    unspoken.append(item)
                try:
                    self.audio_queue.task_done()
                except ValueError:
                    pass
            except Exception:
                break
        return unspoken

    def interrupt(self) -> dict:
        """Immediately silences playback in <5ms and returns spoken/unspoken summary."""
        with self._state_lock:
            self._turn_epoch += 1
            self.stop_requested.set()
            spoken_copy = list(self.spoken_sentences)
            cur_sent = self.current_sentence

        try:
            mci = ctypes.windll.winmm.mciSendStringW
            mci("stop all", None, 0, None)
            mci("close all", None, 0, None)
        except Exception:
            pass

        unspoken = self._drain_queues()
        with self._state_lock:
            self.is_playing = False
            self.is_busy = False
            self.current_alias = None

        res = {
            "spoken": spoken_copy,
            "interrupted_during": cur_sent,
            "unspoken_remaining": unspoken,
        }
        logger.info(f"🛑 Speech interrupted! Spoken: {len(res['spoken'])} sents, Unspoken: {len(res['unspoken_remaining'])} sents.")
        return res

    def _synth_worker(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        temp_dir = tempfile.gettempdir()
        counter = 0

        while True:
            try:
                item = self.audio_queue.get()
                if item is None:
                    self.ready_queue.put(None)
                    try:
                        self.audio_queue.task_done()
                    except ValueError:
                        pass
                    break

                if isinstance(item, tuple) and len(item) == 2:
                    item_epoch, text = item
                else:
                    with self._state_lock:
                        item_epoch = self._turn_epoch
                    text = item

                try:
                    with self._state_lock:
                        stale = item_epoch != self._turn_epoch or self.stop_requested.is_set()
                    if stale:
                        continue

                    with self._state_lock:
                        self.is_busy = True

                    counter += 1
                    output_file = os.path.join(temp_dir, f"tanvi_tts_{os.getpid()}_{counter}.mp3")
                    alias = f"tanvi_media_{os.getpid()}_{counter}"

                    if self.provider == "gcp" and self.gcp_client:
                        self._synthesize_gcp(text, output_file)
                    else:
                        self._synthesize_edge(text, output_file, loop)

                    with self._state_lock:
                        stale = item_epoch != self._turn_epoch or self.stop_requested.is_set()
                    if stale:
                        if os.path.exists(output_file):
                            try:
                                os.remove(output_file)
                            except Exception:
                                pass
                        continue

                    self.ready_queue.put({
                        "epoch": item_epoch,
                        "text": text,
                        "file": output_file,
                        "alias": alias,
                    })
                except Exception as e:
                    logger.error(f"TTS synthesis error: {e}")
                finally:
                    with self._state_lock:
                        if self.audio_queue.empty() and self.ready_queue.empty():
                            self.is_busy = False
                    try:
                        self.audio_queue.task_done()
                    except ValueError:
                        pass
            except Exception as loop_err:
                logger.error(f"TTS synth worker error: {loop_err}")
                time.sleep(0.05)

        loop.close()

    def _play_worker(self):
        mci = ctypes.windll.winmm.mciSendStringW
        status_buf = ctypes.create_unicode_buffer(64)

        while True:
            try:
                payload = self.ready_queue.get()
                if payload is None:
                    try:
                        self.ready_queue.task_done()
                    except ValueError:
                        pass
                    break

                output_file = payload.get("file")
                alias = payload.get("alias")
                text = payload.get("text", "")
                item_epoch = payload.get("epoch", 0)

                try:
                    with self._state_lock:
                        if item_epoch != self._turn_epoch or self.stop_requested.is_set():
                            continue
                        self.current_sentence = text
                        self.current_alias = alias
                        self.is_playing = True
                        self.is_busy = True

                    open_res = mci(f'open "{output_file}" alias {alias}', None, 0, None)
                    if open_res == 0:
                        mci(f"set {alias} time format milliseconds", None, 0, None)
                        len_buf = ctypes.create_unicode_buffer(32)
                        duration_s = 0.0
                        if mci(f"status {alias} length", len_buf, 32, None) == 0:
                            try:
                                duration_s = int(len_buf.value) / 1000.0
                            except ValueError:
                                duration_s = 0.0
                        mci(f"play {alias}", None, 0, None)
                        play_start = time.time()
                        max_play_time = playback_timeout(duration_s, text)

                        while True:
                            with self._state_lock:
                                stop_now = self.stop_requested.is_set() or (item_epoch != self._turn_epoch)
                            if stop_now:
                                mci(f"stop {alias}", None, 0, None)
                                mci(f"close {alias}", None, 0, None)
                                break
                            mci(f"status {alias} mode", status_buf, 64, None)
                            if status_buf.value != "playing":
                                mci(f"close {alias}", None, 0, None)
                                with self._state_lock:
                                    self.spoken_sentences.append(text)
                                break
                            if time.time() - play_start > max_play_time:
                                logger.warning(f"Audio playback timeout exceeded ({max_play_time:.1f}s, len={len(text)}).")
                                mci(f"stop {alias}", None, 0, None)
                                mci(f"close {alias}", None, 0, None)
                                break
                            time.sleep(0.02)
                    else:
                        logger.warning(f"Failed to open audio in MCI (error code: {open_res}) for file: {output_file}")
                except Exception as e:
                    logger.error(f"Error during audio playback: {e}")
                    try:
                        mci("stop all", None, 0, None)
                        mci("close all", None, 0, None)
                    except Exception:
                        pass
                finally:
                    with self._state_lock:
                        self.is_playing = False
                        self.current_alias = None
                        if self.audio_queue.empty() and self.ready_queue.empty():
                            self.is_busy = False
                    if output_file and os.path.exists(output_file):
                        try:
                            os.remove(output_file)
                        except Exception:
                            pass
                    try:
                        self.ready_queue.task_done()
                    except ValueError:
                        pass
            except Exception as loop_err:
                logger.error(f"TTS play worker error: {loop_err}")
                time.sleep(0.05)

    def _synthesize_edge(self, text, output_file, loop):
        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate_str)
        loop.run_until_complete(communicate.save(output_file))

    def _synthesize_gcp(self, text, output_file):
        synthesis_input = texttospeech.SynthesisInput(text=text)
        lang_code = "-".join(self.voice.split("-")[:2]) if "-" in self.voice else "en-US"
        voice_params = texttospeech.VoiceSelectionParams(language_code=lang_code, name=self.voice)
        audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3, speaking_rate=self.speed)
        response = self.gcp_client.synthesize_speech(input=synthesis_input, voice=voice_params, audio_config=audio_config)
        with open(output_file, "wb") as out:
            out.write(response.audio_content)

    def set_speed(self, speed: float):
        self.speed = max(0.6, min(2.0, float(speed)))
        rate_diff = int((self.speed - 1.0) * 100)
        self.rate_str = f"+{rate_diff}%" if rate_diff >= 0 else f"{rate_diff}%"
        logger.info(f"🎙️ Speaking speed dynamically updated to: {self.speed:.2f}x ({self.rate_str})")
        return self.speed

    def speak(self, text):
        """Chunks long text naturally and enqueues it for pipelined synthesis + playback."""
        if not text or not text.strip():
            return

        chunks = split_speech_chunks(text, max_len=320)
        if not chunks:
            return

        with self._state_lock:
            # Start a fresh speech epoch if previously stopped, without racing ongoing interrupts
            if self.stop_requested.is_set() and not self.is_playing:
                self.stop_requested.clear()
            epoch = self._turn_epoch

        self._ensure_workers()
        from tanvi.utils.logger import redact_sensitive_text, show_transcript
        for chunk in chunks:
            logger.info(f"Speaking: {redact_sensitive_text(chunk, 'speech')}")
            show_transcript("TANVI", chunk)
            self.audio_queue.put((epoch, chunk))

    def wait_until_finished(self):
        self.audio_queue.join()
        self.ready_queue.join()
        while self.is_active:
            time.sleep(0.01)

    def stop(self):
        self.interrupt()
        self.audio_queue.put(None)
        self.synth_thread.join(timeout=1.5)
        self.play_thread.join(timeout=1.5)
