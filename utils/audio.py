import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1280

def int16_to_float32(audio_data: np.ndarray) -> np.ndarray:
    """Convert int16 audio array to float32 normalized [-1.0, 1.0]"""
    return audio_data.astype(np.float32) / 32768.0

def float32_to_int16(audio_data: np.ndarray) -> np.ndarray:
    """Convert float32 normalized audio to int16"""
    return (audio_data * 32767).astype(np.int16)
