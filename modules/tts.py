import asyncio
import ctypes
import os
import threading
import queue
import time
import tempfile
from utils.logger import get_logger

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

class TextToSpeech:
    def __init__(self, provider="edge_tts", voice="en-US-AvaNeural", speed=1.05, credentials_file="config/gcp_credentials.json", **kwargs):
        self.provider = provider.lower()
        self.voice = voice
        self.speed = speed
        self.credentials_file = credentials_file
        
        # Rate formatting for Edge-TTS
        rate_diff = int((speed - 1.0) * 100)
        self.rate_str = f"+{rate_diff}%" if rate_diff >= 0 else f"{rate_diff}%"
        
        # Initialize GCP client if requested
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
                # If falling back and voice was a GCP Journey/Studio voice, set to Ava
                if "Journey" in self.voice or "Studio" in self.voice or "Neural2" in self.voice:
                    self.voice = "en-US-AvaNeural"

        if self.provider == "edge_tts":
            logger.info(f"Neural TTS initialized (Voice: {self.voice}).")

        self.audio_queue = queue.Queue()
        self.stop_requested = threading.Event()
        self.is_busy = False
        self.is_playing = False
        self.current_alias = None
        self.current_sentence = None
        self.spoken_sentences = []
        
        self.play_thread = threading.Thread(target=self._play_worker, daemon=True)
        self.play_thread.start()

    @property
    def is_active(self) -> bool:
        """Returns True if the TTS system is synthesizing, playing, or has pending items."""
        return self.is_busy or self.is_playing or not self.audio_queue.empty()

    def reset_turn_tracking(self):
        """Resets tracking of spoken sentences for a new conversation turn."""
        self.stop_requested.clear()
        self.spoken_sentences = []
        self.current_sentence = None
        self.is_playing = False
        self.is_busy = False
        if not self.play_thread.is_alive():
            logger.warning("TTS play thread was not alive! Reviving worker thread...")
            self.play_thread = threading.Thread(target=self._play_worker, daemon=True)
            self.play_thread.start()

    def interrupt(self) -> dict:
        """
        Immediately silences playback in <5ms.
        Returns a dict of what was spoken, what was in progress, and what remained unplayed.
        """
        self.stop_requested.set()
        mci = ctypes.windll.winmm.mciSendStringW
        mci('stop all', None, 0, None)
        mci('close all', None, 0, None)
            
        unspoken = []
        while not self.audio_queue.empty():
            try:
                item = self.audio_queue.get_nowait()
                if item is not None and item != "":
                    unspoken.append(item)
                try:
                    self.audio_queue.task_done()
                except ValueError:
                    pass
            except Exception:
                break
                
        self.is_playing = False
        self.is_busy = False
        self.current_alias = None
        res = {
            'spoken': list(self.spoken_sentences),
            'interrupted_during': self.current_sentence,
            'unspoken_remaining': unspoken
        }
        logger.info(f"🛑 Speech interrupted! Spoken: {len(res['spoken'])} sents, Unspoken: {len(res['unspoken_remaining'])} sents.")
        return res

    def _play_worker(self):
        """Background thread to synthesize text and play audio via Windows native MCI with interruptibility."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        mci = ctypes.windll.winmm.mciSendStringW
        status_buf = ctypes.create_unicode_buffer(64)
        temp_dir = tempfile.gettempdir()
        counter = 0
        
        while True:
            try:
                text = self.audio_queue.get()
                if text is None:
                    try:
                        self.audio_queue.task_done()
                    except ValueError:
                        pass
                    break
                    
                if self.stop_requested.is_set():
                    try:
                        self.audio_queue.task_done()
                    except ValueError:
                        pass
                    continue
                    
                self.is_busy = True
                output_file = None
                try:
                    counter += 1
                    output_file = os.path.join(temp_dir, f"tanvi_tts_{os.getpid()}_{counter}.mp3")
                    alias = f"tanvi_media_{os.getpid()}_{counter}"
                    self.current_sentence = text
                    
                    # Synthesize using active provider
                    if self.provider == "gcp" and self.gcp_client:
                        self._synthesize_gcp(text, output_file)
                    else:
                        self._synthesize_edge(text, output_file, loop)
                    
                    if self.stop_requested.is_set():
                        continue

                    # Play using native Windows MCI asynchronously
                    self.current_alias = alias
                    self.is_playing = True
                    
                    open_res = mci(f'open "{output_file}" alias {alias}', None, 0, None)
                    if open_res == 0:
                        mci(f'play {alias}', None, 0, None)
                        play_start = time.time()
                        max_play_time = min(25.0, max(8.0, len(text) * 0.15))
                        
                        # Poll playback progress until finished or interrupted
                        while True:
                            if self.stop_requested.is_set():
                                mci(f'stop {alias}', None, 0, None)
                                mci(f'close {alias}', None, 0, None)
                                break
                            mci(f'status {alias} mode', status_buf, 64, None)
                            if status_buf.value != 'playing':
                                # Naturally completed
                                mci(f'close {alias}', None, 0, None)
                                self.spoken_sentences.append(text)
                                break
                            if time.time() - play_start > max_play_time:
                                logger.warning(f"Audio playback timeout exceeded ({max_play_time:.1f}s) for: '{text[:30]}...'")
                                mci(f'stop {alias}', None, 0, None)
                                mci(f'close {alias}', None, 0, None)
                                break
                            time.sleep(0.02) # 20ms poll
                    else:
                        logger.warning(f"Failed to open audio in MCI (error code: {open_res}) for file: {output_file}")
                    
                    self.is_playing = False
                    self.current_alias = None
                        
                except Exception as e:
                    logger.error(f"Error during audio playback: {e}")
                    try:
                        mci('stop all', None, 0, None)
                        mci('close all', None, 0, None)
                    except Exception:
                        pass
                    self.is_playing = False
                    self.current_alias = None
                    
                finally:
                    self.is_busy = False
                    if output_file and os.path.exists(output_file):
                        try:
                            os.remove(output_file)
                        except Exception:
                            pass
                    try:
                        self.audio_queue.task_done()
                    except ValueError:
                        pass
            except Exception as loop_err:
                logger.error(f"Unexpected error in TTS worker loop: {loop_err}")
                self.is_busy = False
                self.is_playing = False
                time.sleep(0.05)
        
        loop.close()

    def _synthesize_edge(self, text, output_file, loop):
        """Synthesize using Edge-TTS."""
        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate_str)
        loop.run_until_complete(communicate.save(output_file))

    def _synthesize_gcp(self, text, output_file):
        """Synthesize using Google Cloud Text-to-Speech."""
        synthesis_input = texttospeech.SynthesisInput(text=text)
        
        lang_code = "-".join(self.voice.split("-")[:2]) if "-" in self.voice else "en-US"
        voice_params = texttospeech.VoiceSelectionParams(
            language_code=lang_code,
            name=self.voice
        )
        
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3,
            speaking_rate=self.speed
        )
        
        response = self.gcp_client.synthesize_speech(
            input=synthesis_input,
            voice=voice_params,
            audio_config=audio_config
        )
        
        with open(output_file, "wb") as out:
            out.write(response.audio_content)

    def set_speed(self, speed: float):
        """Dynamically updates the speaking speed multiplier (e.g. 0.8 = slower, 1.05 = normal, 1.3 = fast)."""
        self.speed = max(0.6, min(2.0, float(speed)))
        rate_diff = int((self.speed - 1.0) * 100)
        self.rate_str = f"+{rate_diff}%" if rate_diff >= 0 else f"{rate_diff}%"
        logger.info(f"🎙️ Speaking speed dynamically updated to: {self.speed:.2f}x ({self.rate_str})")
        return self.speed

    def speak(self, text):
        """Enqueue text for generation and playback."""
        if not text or not text.strip():
            return
            
        clean_text = text.strip()
        # Defensive guard: Truncate pathological runaway sentences to 350 chars
        if len(clean_text) > 350:
            clean_text = clean_text[:350] + "..."
            
        # Ensure stop_requested is cleared so incoming speech is not discarded
        self.stop_requested.clear()
        
        # Self-healing watchdog: revive worker thread if it ever died
        if not self.play_thread.is_alive():
            logger.warning("TTS play thread was not alive! Reviving worker thread...")
            self.play_thread = threading.Thread(target=self._play_worker, daemon=True)
            self.play_thread.start()
            
        logger.info(f"Speaking: '{clean_text}'")
        self.audio_queue.put(clean_text)

    def wait_until_finished(self):
        """Block until all queued text has been spoken."""
        self.audio_queue.join()
        while self.is_active:
            time.sleep(0.01)

    def stop(self):
        """Stop the TTS engine."""
        self.audio_queue.put(None)
        self.play_thread.join()
