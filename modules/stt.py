import logging
import sounddevice as sd
import numpy as np
import yaml
import requests
import wave
import io

logger = logging.getLogger(__name__)

class SpeechToText:
    def __init__(self, api_key: str, model_size="whisper-large-v3", language="en", silence_threshold=0.015, max_recording_seconds=30, prompt_context=None, offline_model_size="base.en"):
        self.api_key = api_key
        self.model_size = model_size
        self.language = language
        self.silence_threshold = silence_threshold
        self.max_recording_seconds = max_recording_seconds
        self.sample_rate = 16000
        self.offline_model_size = offline_model_size
        self._local_whisper = None
        self.prompt_context = prompt_context or (
            "T.A.N.V.I., Tanvi, Chaitanya, Parth, Parth1, Tanvir Ranade, WhatsApp, "
            "How are you doing, message, chat, video call, dinner, bro, desktop, screen, timer."
        )
        
        if not self.api_key:
            logger.warning("No Groq API key found! Will rely on local offline Whisper fallback if available.")
        else:
            logger.info(f"Loaded Groq Cloud STT (Model: {model_size}) + Local Offline Fallback ({offline_model_size})")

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
                initial_prompt=self.prompt_context,
                beam_size=2,
                vad_filter=True
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
            logger.info(f"Offline Whisper transcribed: '{text}'")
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
        if re.match(r'^(?:\[?\d{1,2}:\d{2}(?:\.\d+)?(?:\]|(?:\s*-->\s*\d{1,2}:\d{2}))?)+$', text):
            logger.debug(f"Ignored Whisper timestamp artifact: '{text}'")
            return ""
        if re.match(r'^[\[\(].*?[\]\)]$', text) or text == '♪':
            logger.debug(f"Ignored Whisper bracket annotation: '{text}'")
            return ""
        hallucinations = {
            "thank you.", "thank you", "subscribe to my channel",
            "thanks for watching", "i'm sorry.", "i'm sorry",
            "the", "you", "bye", "subtitles by", "captioned by",
            "thank you for watching."
        }
        if text.lower().strip() in hallucinations:
            logger.debug(f"Ignored known Whisper hallucination: '{text}'")
            return ""
        clean_text = text.translate(str.maketrans('', '', string.punctuation)).strip()
        if len(clean_text) < 2:
            logger.debug(f"Ignored stray punctuation/noise: '{text}'")
            return ""
        return text

    def record_audio(self, silence_duration=1.5):
        """
        Records audio from the mic, waiting for the user to speak, and stops after a period of silence.
        Returns a float32 numpy array.
        
        Improvements:
        - Waits up to 5 seconds for the user to START speaking (initial grace period)
        - Requires at least 0.3s of continuous speech before arming the silence detector
        - Uses 1.5s of post-speech silence to mark the end
        """
        logger.info("Listening...")
        
        chunk_size = 1024
        audio_chunks = []
        silent_chunks = 0
        speech_chunks = 0
        has_spoken = False
        
        max_silent_chunks = int((self.sample_rate / chunk_size) * silence_duration)
        max_total_chunks = int((self.sample_rate / chunk_size) * self.max_recording_seconds)
        max_initial_wait_chunks = int((self.sample_rate / chunk_size) * 5.0)  # 5 second grace period
        min_speech_chunks = int((self.sample_rate / chunk_size) * 0.3)  # 0.3s minimum speech
        initial_wait_chunks = 0
        
        stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype='float32', blocksize=chunk_size)
        
        with stream:
            while len(audio_chunks) < max_total_chunks:
                chunk, overflow = stream.read(chunk_size)
                if overflow:
                    logger.debug("Audio buffer overflow")
                
                audio_chunks.append(chunk.flatten())
                
                # Calculate volume using Root Mean Square (RMS)
                rms = np.sqrt(np.mean(chunk**2))
                
                if rms >= self.silence_threshold:
                    speech_chunks += 1
                    silent_chunks = 0
                    if speech_chunks >= min_speech_chunks:
                        has_spoken = True
                elif has_spoken:
                    silent_chunks += 1
                else:
                    # Still waiting for user to start speaking
                    initial_wait_chunks += 1
                    if initial_wait_chunks >= max_initial_wait_chunks:
                        logger.debug("No speech detected within initial wait period.")
                        break
                
                # If they finished their sentence and paused, stop recording.
                if has_spoken and silent_chunks > max_silent_chunks:
                    logger.debug("Silence detected. Ending recording.")
                    break
                    
        audio_data = np.concatenate(audio_chunks)
        logger.info("Stopped listening.")
        return audio_data

    def record_push_to_talk(self, is_pressed_fn, max_duration=60.0):
        """
        Records audio continuously while is_pressed_fn() returns True (Wispr Flow style).
        Includes a 0.15s post-roll buffer when released to ensure trailing speech/consonants aren't clipped.
        """
        logger.info("Listening (Hold active)...")
        chunk_size = 1024
        audio_chunks = []
        
        stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype='float32', blocksize=chunk_size)
        
        with stream:
            # Capture speech while key is held
            while is_pressed_fn():
                chunk, overflow = stream.read(chunk_size)
                audio_chunks.append(chunk.flatten())
                if len(audio_chunks) * (chunk_size / self.sample_rate) > max_duration:
                    logger.warning("Max recording duration reached.")
                    break
            
            # Post-roll buffer (~150ms) to ensure trailing consonants aren't clipped
            post_roll_chunks = int((self.sample_rate / chunk_size) * 0.15)
            for _ in range(post_roll_chunks):
                chunk, _ = stream.read(chunk_size)
                audio_chunks.append(chunk.flatten())
                
        if not audio_chunks:
            return np.array([], dtype=np.float32)
            
        audio_data = np.concatenate(audio_chunks)
        duration = len(audio_data) / self.sample_rate
        
        # Discard accidental micro-taps (< 0.25s)
        if duration < 0.25:
            logger.debug(f"Audio tap too brief ({duration:.2f}s). Ignoring.")
            return np.array([], dtype=np.float32)
            
        logger.info(f"Captured {duration:.2f}s of audio.")
        return audio_data

    def transcribe(self, audio_data):
        """
        Packages the audio data into a WAV file and transcribes it instantly via Groq API.
        Includes pre-flight energy checks and comprehensive hallucination guards.
        """
        if audio_data is None or len(audio_data) == 0:
            return ""
            
        # Minimum audio length guard: under 100ms cannot contain spoken words
        if len(audio_data) < int(self.sample_rate * 0.1):
            return ""
            
        # Numerical stability guard: ignore corrupted buffers with NaN/Inf values
        if not np.all(np.isfinite(audio_data)):
            logger.debug("Audio buffer contained non-finite values (NaN/Inf). Ignoring.")
            return ""
            
        # 1. Pre-flight silence/energy guard: don't waste API calls on near-zero RMS energy
        rms = float(np.sqrt(np.mean(audio_data**2)))
        if rms < 0.003:
            logger.debug(f"Audio below audible energy threshold (RMS: {rms:.5f}). Ignoring.")
            return ""
            
        logger.info(f"Transcribing via Groq Cloud (RMS: {rms:.4f})...")
        
        # Convert float32 array (-1.0 to 1.0) to int16 format
        audio_int16 = np.int16(audio_data * 32767)
        
        # Create an in-memory WAV file
        wav_io = io.BytesIO()
        with wave.open(wav_io, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2) # 2 bytes = 16 bit
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())
            
        wav_io.seek(0)
        
        try:
            if not self.api_key:
                raise requests.exceptions.ConnectionError("Missing Groq API key; switching to offline Whisper.")

            data_payload = {
                "model": self.model_size,
                "language": self.language,
                "temperature": 0.0
            }
            if self.prompt_context:
                data_payload["prompt"] = self.prompt_context

            # Send the WAV file directly to Groq
            response = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": ("audio.wav", wav_io, "audio/wav")},
                data=data_payload,
                timeout=10
            )
            response.raise_for_status()
            
            result = response.json()
            text = result.get('text', '').strip()
            return self._filter_hallucinations(text)
            
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, Exception) as e:
            if isinstance(e, requests.exceptions.ConnectionError):
                logger.warning("Cannot reach Groq API — falling back to local offline Whisper...")
            else:
                logger.warning(f"Groq API error ({e}) — attempting local offline Whisper fallback...")
                if hasattr(e, 'response') and e.response is not None:
                    logger.debug(f"Groq response body: {e.response.text}")

            offline_text = self._transcribe_offline(audio_data)
            return self._filter_hallucinations(offline_text)

    def listen_and_transcribe(self):
        """Helper function that records and immediately transcribes."""
        audio = self.record_audio()
        text = self.transcribe(audio)
        return text


# Quick test block if you run this file directly
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    with open("../config/settings.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    stt_conf = config["stt"]
    
    print("\n===========================================")
    print("T.A.N.V.I. STT Tester (Groq Cloud API)")
    print("===========================================\n")
    
    stt = SpeechToText(
        api_key=stt_conf.get("api_key"),
        model_size=stt_conf["model"],
        language=stt_conf["language"],
        silence_threshold=stt_conf["silence_threshold"],
        max_recording_seconds=stt_conf["max_recording_seconds"]
    )
    
    print("\n--> Say a sentence or two into your mic, then pause for 1 second...")
    transcribed_text = stt.listen_and_transcribe()
    print(f"\n📝 You said: \"{transcribed_text}\"\n")
