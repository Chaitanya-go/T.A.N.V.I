from collections import deque
import io
import threading
import time
import wave
import numpy as np
import requests
import sounddevice as sd
from tanvi.utils.logger import get_logger

logger = get_logger("STT")

DEFAULT_GENERIC_PROMPT = "T.A.N.V.I., desktop, screen, timer, WhatsApp, email, message, file."
# Always appended to the recognition prompt so command words and spoken usernames are transcribed reliably.
COMMAND_VOCABULARY = (
    "Draft a message. Send it. Yes, same person. That's him. "
    "WhatsApp username @chaitanya_joshi31 (at sign, underscore, digits)."
)
# Whisper confidence heuristics: below this average log-probability, or above this no-speech
# probability, the transcript is treated as uncertain and TANVI asks before acting on it.
UNCERTAIN_AVG_LOGPROB = -1.0
UNCERTAIN_NO_SPEECH_PROB = 0.6


class SpeechToText:
    def __init__(
        self,
        api_key: str,
        model_size="whisper-large-v3",
        language="en",
        silence_threshold=0.015,
        max_recording_seconds=30,
        prompt_context=None,
        offline_model_size="base.en",
        always_open_mic: bool = True,
        pre_roll_ms: int = 220,
    ):
        self.api_key = api_key
        self.model_size = model_size
        self.language = language
        self.silence_threshold = silence_threshold
        self.max_recording_seconds = max_recording_seconds
        self.sample_rate = 16000
        self.chunk_size = 1024
        self.offline_model_size = offline_model_size
        self._local_whisper = None
        self.prompt_context = (prompt_context or "").strip() or DEFAULT_GENERIC_PROMPT
        self._context_terms = []  # recent contact names / handles to bias recognition
        self.last_transcript_uncertain = False

        # Always-open rolling pre-roll mic ring buffer (prevents clipping first 100-200ms)
        self.always_open_mic = always_open_mic
        self.pre_roll_ms = max(0, int(pre_roll_ms))
        max_pre_chunks = max(1, int((self.sample_rate / self.chunk_size) * (self.pre_roll_ms / 1000.0)) + 1)
        self._ring_buffer = deque(maxlen=max_pre_chunks)
        self._live_capture_chunks = None
        self._audio_lock = threading.Lock()
        self._bg_stream = None
        self._chime_ignore_until = 0.0

        if not self.api_key:
            logger.warning("No Groq API key found! Will rely on local offline Whisper fallback if available.")
        else:
            logger.info(f"Loaded Groq Cloud STT (Model: {model_size}) + Local Offline Fallback ({offline_model_size})")

    def _on_audio_callback(self, indata, frames, time_info, status):
        now = time.monotonic()
        if now < self._chime_ignore_until:
            return
        chunk = indata[:, 0].copy() if indata.ndim > 1 else indata.flatten().copy()
        with self._audio_lock:
            if self._live_capture_chunks is not None:
                self._live_capture_chunks.append(chunk)
            else:
                self._ring_buffer.append(chunk)

    def start_background_stream(self) -> bool:
        """Opens a low-overhead continuous InputStream maintaining a rolling pre-roll ring buffer."""
        if not self.always_open_mic or self._bg_stream is not None:
            return self._bg_stream is not None
        try:
            self._bg_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_size,
                callback=self._on_audio_callback,
            )
            self._bg_stream.start()
            logger.info(f"🎙️ Rolling mic ring buffer armed ({self.pre_roll_ms}ms pre-roll).")
            return True
        except Exception as e:
            logger.debug(f"Background mic stream unavailable (falling back to per-turn stream): {e}")
            self._bg_stream = None
            return False

    def stop_background_stream(self):
        """Cleanly closes the continuous InputStream on shutdown."""
        if self._bg_stream is not None:
            try:
                self._bg_stream.stop()
                self._bg_stream.close()
            except Exception:
                pass
            self._bg_stream = None

    def mark_chime_played(self, mute_seconds: float = 0.14):
        """Drops audio frames during the short chime playback window and flushes stale pre-roll chime artifacts."""
        self._chime_ignore_until = time.monotonic() + mute_seconds
        with self._audio_lock:
            self._ring_buffer.clear()

    def add_context_terms(self, terms) -> None:
        """Remembers up to 8 recent names (e.g. the verified WhatsApp contact) to bias recognition."""
        for term in terms or ():
            t = str(term or "").strip()
            if not t or len(t) > 60:
                continue
            if t in self._context_terms:
                self._context_terms.remove(t)
            self._context_terms.append(t)
        self._context_terms = self._context_terms[-8:]

    def recognition_prompt(self) -> str:
        """Base prompt + command vocabulary + recent contact names (kept short for Whisper)."""
        parts = [self.prompt_context, COMMAND_VOCABULARY]
        if self._context_terms:
            parts.append("Contacts: " + ", ".join(self._context_terms) + ".")
        return " ".join(p for p in parts if p)[:800]

    @staticmethod
    def _segments_uncertain(segments) -> bool:
        """True when any segment has low confidence or looks like non-speech."""
        for seg in segments or ():
            get = seg.get if isinstance(seg, dict) else (lambda k, _s=seg: getattr(_s, k, None))
            avg_lp = get("avg_logprob")
            no_speech = get("no_speech_prob")
            if isinstance(avg_lp, (int, float)) and avg_lp < UNCERTAIN_AVG_LOGPROB:
                return True
            if isinstance(no_speech, (int, float)) and no_speech > UNCERTAIN_NO_SPEECH_PROB:
                return True
        return False

    def _transcribe_offline(self, audio_data: np.ndarray) -> str:
        """Offline fallback transcription using local faster-whisper when Groq is unreachable."""
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            logger.error("faster-whisper is not installed for offline fallback.")
            return ""

        try:
            if self._local_whisper is None:
                logger.info(f"Loading local offline Whisper model '{self.offline_model_size}' (int8 CPU)...")
                self._local_whisper = WhisperModel(self.offline_model_size, device="cpu", compute_type="int8")

            segments, _ = self._local_whisper.transcribe(
                audio_data.astype(np.float32),
                language=self.language if self.language else "en",
                initial_prompt=self.recognition_prompt(),
                beam_size=2,
                vad_filter=True,
            )
            segments = list(segments)
            self.last_transcript_uncertain = self._segments_uncertain(segments)
            text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
            from tanvi.utils.logger import redact_sensitive_text
            logger.info(f"Offline Whisper transcribed: {redact_sensitive_text(text, 'transcript')}")
            return text
        except Exception as e:
            logger.error(f"Offline Whisper fallback error: {e}")
            return ""

    def _filter_hallucinations(self, text: str) -> str:
        """Filters Whisper timestamp/bracket/silence artifacts cleanly."""
        import re
        import string
        if not text:
            return ""
        text = text.strip()
        if re.match(r"^(?:\[?\d{1,2}:\d{2}(?:\.\d+)?(?:\]|(?:\s*-->\s*\d{1,2}:\d{2}))?)+$", text):
            return ""
        if re.match(r"^[\[\(].*?[\]\)]$", text) or text == "♪":
            return ""
        hallucinations = {
            "thank you.", "thank you", "subscribe to my channel",
            "thanks for watching", "i'm sorry.", "i'm sorry",
            "the", "you", "bye", "subtitles by", "captioned by",
            "thank you for watching.",
        }
        if text.lower().strip() in hallucinations:
            return ""
        clean_text = text.translate(str.maketrans("", "", string.punctuation)).strip()
        if len(clean_text) < 2:
            return ""
        return text

    def record_audio(self, silence_duration=1.5):
        """Records audio waiting for speech and stops after post-speech silence."""
        logger.info("Listening...")
        chunk_size = self.chunk_size
        audio_chunks = []
        silent_chunks = 0
        speech_chunks = 0
        has_spoken = False

        max_silent_chunks = int((self.sample_rate / chunk_size) * silence_duration)
        max_total_chunks = int((self.sample_rate / chunk_size) * self.max_recording_seconds)
        max_initial_wait_chunks = int((self.sample_rate / chunk_size) * 5.0)
        min_speech_chunks = int((self.sample_rate / chunk_size) * 0.3)
        initial_wait_chunks = 0

        stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=chunk_size)
        with stream:
            while len(audio_chunks) < max_total_chunks:
                chunk, overflow = stream.read(chunk_size)
                if overflow:
                    logger.debug("Audio buffer overflow")
                audio_chunks.append(chunk.flatten())
                rms = np.sqrt(np.mean(chunk ** 2))
                if rms >= self.silence_threshold:
                    speech_chunks += 1
                    silent_chunks = 0
                    if speech_chunks >= min_speech_chunks:
                        has_spoken = True
                elif has_spoken:
                    silent_chunks += 1
                else:
                    initial_wait_chunks += 1
                    if initial_wait_chunks >= max_initial_wait_chunks:
                        break
                if has_spoken and silent_chunks > max_silent_chunks:
                    break

        audio_data = np.concatenate(audio_chunks) if audio_chunks else np.array([], dtype=np.float32)
        logger.info("Stopped listening.")
        return audio_data

    def record_push_to_talk(self, is_pressed_fn, max_duration=60.0):
        """
        Records continuously while `is_pressed_fn()` returns True.
        Uses the always-open rolling pre-roll buffer when active (zero startup clipping),
        falling back to opening a dedicated InputStream otherwise.
        """
        logger.info("Listening (Hold active)...")

        if self._bg_stream is not None:
            with self._audio_lock:
                self._live_capture_chunks = list(self._ring_buffer)
                self._ring_buffer.clear()

            start_ts = time.monotonic()
            try:
                while is_pressed_fn():
                    if time.monotonic() - start_ts > max_duration:
                        logger.warning("Max recording duration reached.")
                        break
                    time.sleep(0.02)
                time.sleep(0.15)  # 150ms post-roll for trailing consonants
            finally:
                with self._audio_lock:
                    audio_chunks = list(self._live_capture_chunks or [])
                    self._live_capture_chunks = None
        else:
            chunk_size = self.chunk_size
            audio_chunks = []
            stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=chunk_size)
            with stream:
                while is_pressed_fn():
                    chunk, _ = stream.read(chunk_size)
                    audio_chunks.append(chunk.flatten())
                    if len(audio_chunks) * (chunk_size / self.sample_rate) > max_duration:
                        logger.warning("Max recording duration reached.")
                        break
                post_roll_chunks = int((self.sample_rate / chunk_size) * 0.15)
                for _ in range(post_roll_chunks):
                    chunk, _ = stream.read(chunk_size)
                    audio_chunks.append(chunk.flatten())

        if not audio_chunks:
            return np.array([], dtype=np.float32)

        audio_data = np.concatenate(audio_chunks)
        duration = len(audio_data) / self.sample_rate
        if duration < 0.25:
            logger.debug(f"Audio tap too brief ({duration:.2f}s). Ignoring.")
            return np.array([], dtype=np.float32)

        logger.info(f"Captured {duration:.2f}s of audio.")
        return audio_data

    def transcribe(self, audio_data):
        """Transcriptions via Groq Whisper API with local faster-whisper offline fallback."""
        if audio_data is None or len(audio_data) == 0:
            return ""
        if len(audio_data) < int(self.sample_rate * 0.1):
            return ""
        if not np.all(np.isfinite(audio_data)):
            return ""

        self.last_transcript_uncertain = False
        rms = float(np.sqrt(np.mean(audio_data ** 2)))
        if rms < 0.003:
            return ""

        logger.info(f"Transcribing via Groq Cloud (RMS: {rms:.4f})...")
        audio_int16 = np.int16(audio_data * 32767)
        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())
        wav_io.seek(0)

        try:
            if not self.api_key:
                raise requests.exceptions.ConnectionError("Missing Groq API key; switching to offline Whisper.")

            data_payload = {
                "model": self.model_size,
                "language": self.language,
                "temperature": 0.0,
                "response_format": "verbose_json",
            }
            prompt = self.recognition_prompt()
            if prompt:
                data_payload["prompt"] = prompt

            response = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": ("audio.wav", wav_io, "audio/wav")},
                data=data_payload,
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            text = (payload.get("text") or "").strip()
            self.last_transcript_uncertain = self._segments_uncertain(payload.get("segments"))
            return self._filter_hallucinations(text)

        except Exception as e:
            logger.warning(f"Groq STT fallback ({e}) — attempting local offline Whisper...")
            offline_text = self._transcribe_offline(audio_data)
            return self._filter_hallucinations(offline_text)

    def listen_and_transcribe(self):
        audio = self.record_audio()
        return self.transcribe(audio)
