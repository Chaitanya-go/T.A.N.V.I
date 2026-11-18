import asyncio
import ctypes
import os
import threading
import queue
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
        self.play_thread = threading.Thread(target=self._play_worker, daemon=True)
        self.play_thread.start()

    def _play_worker(self):
        """Background thread to synthesize text and play audio via Windows native MCI."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        mci = ctypes.windll.winmm.mciSendStringW
        counter = 0
        
        while True:
            text = self.audio_queue.get()
            if text is None:
                self.audio_queue.task_done()
                break
                
            try:
                counter += 1
                output_file = os.path.abspath(f"temp_tts_{counter}.mp3")
                alias = f"media_{counter}"
                
                # Synthesize using active provider
                if self.provider == "gcp" and self.gcp_client:
                    self._synthesize_gcp(text, output_file)
                else:
                    self._synthesize_edge(text, output_file, loop)
                
                # Play using native Windows MCI
                mci(f'open "{output_file}" alias {alias}', None, 0, None)
                mci(f'play {alias} wait', None, 0, None)
                mci(f'close {alias}', None, 0, None)
                
                # Cleanup temp file
                if os.path.exists(output_file):
                    os.remove(output_file)
                    
            except Exception as e:
                logger.error(f"Error during audio playback: {e}")
                
            finally:
                self.audio_queue.task_done()
        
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
        if not text.strip():
            return
            
        logger.info(f"Speaking: '{text}'")
        self.audio_queue.put(text)

    def wait_until_finished(self):
        """Block until all queued text has been spoken."""
        self.audio_queue.join()

    def stop(self):
        """Stop the TTS engine."""
        self.audio_queue.put(None)
        self.play_thread.join()
