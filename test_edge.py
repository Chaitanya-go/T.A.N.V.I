import asyncio
import edge_tts
import ctypes
import os

async def generate_and_play():
    text = "Hello! I am a soft and friendly neural voice. How do I sound?"
    voice = "en-US-AriaNeural" # Very friendly female voice
    output_file = "temp_test.mp3"
    
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_file)
    
    # Play using Windows native MCI (no external libraries needed!)
    mci = ctypes.windll.winmm.mciSendStringW
    mci(f'open "{os.path.abspath(output_file)}" alias media', None, 0, None)
    mci('play media wait', None, 0, None)
    mci('close media', None, 0, None)
    os.remove(output_file)

asyncio.run(generate_and_play())
print("Test completed.")
