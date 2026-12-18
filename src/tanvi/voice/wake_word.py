import sounddevice as sd
import numpy as np
from openwakeword.model import Model
from tanvi.utils.logger import get_logger

logger = get_logger("WakeWord")

class WakeWordDetector:
    def __init__(self, model_paths, threshold=0.5, chunk_size=1280, sample_rate=16000):
        """
        Initializes the openWakeWord detector with multiple models using sounddevice.
        """
        import os
        self.threshold = threshold
        self.chunk_size = chunk_size
        self.sample_rate = sample_rate
        
        # OpenWakeWord expects absolute paths for custom models, otherwise it tries to download them
        abs_paths = [os.path.abspath(p) for p in model_paths]
        
        for path in abs_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"\n❌ ERROR: I cannot find the file '{path}'!\nDid you remember to download the .onnx files from Colab and put them in the T.A.N.V.I/models/ folder?")
                
        logger.info(f"Loading wake word models: {abs_paths}")
        # Initialize openWakeWord with our custom trained models (fixed deprecated kwarg)
        self.oww_model = Model(
            wakeword_models=abs_paths,
            enable_speex_noise_suppression=False,
            vad_threshold=0.1  # Lowered so it doesn't accidentally drop quiet wake words
        )

    def listen_for_wake_word(self, silent=False, threshold_override=None, abort_fn=None):
        """
        Blocks and listens to the microphone until ANY wake word is detected (or abort_fn returns True).
        Returns the name of the wake word that triggered it, or None if aborted.
        """
        if not silent:
            logger.info("Listening for wake words... (Press Ctrl+C to stop)")
            
        self.stop_listening_flag = False
        triggered_word = None
        
        # Use the override if provided, otherwise the config threshold
        active_threshold = threshold_override if threshold_override is not None else self.threshold
        
        # This callback runs automatically every time the mic captures a chunk of audio
        def audio_callback(indata, frames, time, status):
            nonlocal triggered_word
            
            if self.stop_listening_flag or (abort_fn and abort_fn()):
                raise sd.CallbackStop()
                
            if status:
                logger.debug(f"Audio stream status: {status}")
                
            # Flatten the (chunk_size, 1) array to a 1D array
            audio_np = indata.flatten()
            
            # Feed audio chunk into the openWakeWord model
            prediction = self.oww_model.predict(audio_np)
            
            # Check if any wake word passed the active threshold
            for ww_name, score in prediction.items():
                if score >= active_threshold:
                    if not silent:
                        logger.info(f"Wake word DETECTED! ['{ww_name}', Score: {score:.3f}]")
                    triggered_word = ww_name
                    raise sd.CallbackStop() # Stops the audio stream instantly

        try:
            # Open the microphone stream
            with sd.InputStream(
                samplerate=self.sample_rate, 
                channels=1, 
                dtype='int16', 
                blocksize=self.chunk_size, 
                callback=audio_callback
            ):
                # Keep the main thread alive while the audio callback runs in the background
                while triggered_word is None and not self.stop_listening_flag:
                    if abort_fn and abort_fn():
                        break
                    sd.sleep(50)
                    
            return triggered_word
            
        except KeyboardInterrupt:
            logger.info("Wake word listening stopped by user.")
            return None
        except sd.CallbackStop:
            return triggered_word
        except Exception as e:
            logger.error(f"Error during wake word detection: {e}")
            raise

    def stop_listening(self):
        """Forces the listening loop to stop."""
        self.stop_listening_flag = True

    def cleanup(self):
        """No manual cleanup needed for sounddevice contexts."""
        pass


# Quick test block if you run this file directly
if __name__ == "__main__":
    import yaml
    
    # Simple console logger setup
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    
    # Load config manually to find the models
    with open("../config/settings.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    model_paths = ["../" + m for m in config["wake_word"]["models"]]
    threshold = config["wake_word"]["threshold"]
    
    print("\n===========================================")
    print("T.A.N.V.I. Wake Word Tester (sounddevice)")
    print(f"Models: {model_paths}")
    print("===========================================\n")
    
    try:
        detector = WakeWordDetector(model_paths=model_paths, threshold=threshold)
        print("\n--> Say 'Hey TANVI' or 'Hello TANVI'...\n")
        
        triggered_word = detector.listen_for_wake_word()
        
        if triggered_word:
            print(f"\n🎉 Successfully triggered by: {triggered_word}")
    except Exception as e:
        print(f"Failed: {e}")
