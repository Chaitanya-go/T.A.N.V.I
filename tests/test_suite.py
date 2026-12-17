import os
import sys
import time
import psutil
import requests
import wave
import numpy as np
import yaml
import pytest

pytestmark = pytest.mark.live

# Set up paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.utils.logger import get_logger

logger = get_logger("TEST_SUITE")

def run_phase_0():
    logger.info("=== PHASE 0: ENVIRONMENT SANITY CHECKS ===")
    
    # ENV-01: Ollama
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200 and 'qwen2.5:3b' in r.text:
            logger.info("[PASS] ENV-01: Ollama running and qwen2.5:3b loaded.")
        else:
            logger.error(f"[FAIL] ENV-01: Model not found in {r.text}")
    except Exception as e:
        logger.error(f"[FAIL] ENV-01: Ollama connection failed - {e}")
        
    # ENV-02: Groq
    try:
        with open("config/settings.yaml", "r") as f:
            config = yaml.safe_load(f)
        api_key = config["stt"]["api_key"]
        r = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=3)
        if r.status_code == 200:
            logger.info("[PASS] ENV-02: Groq API Key valid.")
        else:
            logger.error(f"[FAIL] ENV-02: Groq API returned {r.status_code}")
    except Exception as e:
        logger.error(f"[FAIL] ENV-02: Groq check failed - {e}")
        
    # ENV-04: RAM
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    if free_gb >= 6.0:
        logger.info(f"[PASS] ENV-04: {free_gb:.1f}GB RAM available.")
    else:
        logger.warning(f"[WARN] ENV-04: Only {free_gb:.1f}GB RAM available. (Needs 6GB+)")

def run_phase_1():
    logger.info("\n=== PHASE 1: UNIT & COMPONENT TESTS ===")
    from tanvi.knowledge.memory import MemoryManager
    from tanvi.knowledge.internet import WebSearcher
    from tanvi.agent.llm import LLMClient
    from tanvi.voice.stt import SpeechToText
    
    # UT-07: Empty memory DB
    test_db = "data/test_memory.db"
    if os.path.exists(test_db): os.remove(test_db)
    mem = MemoryManager(db_path=test_db, legacy_file="none")
    res = mem.search_memory("hello")
    if res == "":
        logger.info("[PASS] UT-07: Empty memory returns gracefully.")
    else:
        logger.error("[FAIL] UT-07: Empty memory returned data.")
        
    # UT-01 & UT-11: Memory save & temporal override
    mem.save_memory("Alex likes tea")
    time.sleep(1) # Ensure different timestamp
    mem.save_memory("Alex likes coffee")
    res = mem.search_memory("What does Alex like to drink?")
    if "tea" in res and "coffee" in res:
        # Check if timestamps are attached
        if "[" in res and "]" in res:
            logger.info("[PASS] UT-01 & UT-11: Memories saved and retrieved with timestamps.")
        else:
            logger.error("[FAIL] UT-11: Timestamps missing from memory retrieval.")
    else:
        logger.error("[FAIL] UT-01: Failed to retrieve facts.")
    
    # UT-02 & UT-08: Internet
    web = WebSearcher(max_results=1)
    res = web.search("Current weather in Tokyo")
    if "System Note" in res and len(res) > 20:
        logger.info("[PASS] UT-02: Internet search returned results.")
    else:
        logger.error("[FAIL] UT-02: Internet search failed.")
        
    # UT-03, UT-09, PT-02: LLM
    with open("config/settings.yaml", "r") as f:
        config = yaml.safe_load(f)
    llm = LLMClient(model_name=config["llm"]["model"], system_prompt=config["llm"]["system_prompt"])
    
    # PT-02: Time to first token
    t0 = time.time()
    stream = llm.chat_stream("Say hello")
    first = next(stream)
    t1 = time.time()
    if (t1 - t0) < 2.0:
        logger.info(f"[PASS] PT-02: Time to first token: {t1-t0:.2f}s")
    else:
        logger.warning(f"[WARN] PT-02: Time to first token slow: {t1-t0:.2f}s")
    
    # Consume rest of stream
    for _ in stream: pass

    # UT-03: XML Tool usage
    llm.reset_conversation()
    full_resp = "".join(list(llm.chat_stream("Search the web for the capital of France")))
    if "<SEARCH>" in full_resp and "France" in full_resp:
        logger.info(f"[PASS] UT-03: LLM generated search tag successfully.")
    else:
        logger.error(f"[FAIL] UT-03: LLM failed to generate tool tag. Output: {full_resp}")

    # UT-10: STT silence
    stt = SpeechToText(api_key=config["stt"]["api_key"])
    silent_audio = np.zeros(16000, dtype=np.float32) # 1 sec of pure silence
    transcription = stt.transcribe(silent_audio)
    if transcription == "":
        logger.info("[PASS] UT-10: Silent audio returned empty string gracefully.")
    else:
        logger.error(f"[FAIL] UT-10: Silent audio transcribed as: '{transcription}'")

    # UT-12: HotkeyDetector (Push-to-Talk)
    from tanvi.voice.hotkey import HotkeyDetector
    hotkey = HotkeyDetector(key_combination="ctrl+alt", feedback_chimes=False)
    state = hotkey.is_pressed()
    logger.info(f"[PASS] UT-12: HotkeyDetector initialized. Current state: {state}")

def run_phase_2():
    logger.info("\n=== PHASE 2: INTEGRATION & FAILURE TESTS ===")
    from tanvi.voice.stt import SpeechToText
    with open("config/settings.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    stt = SpeechToText(api_key="invalid_key_for_testing")
    audio = np.zeros(16000, dtype=np.float32)
    # Testing IT-03 (Groq API Failure)
    res = stt.transcribe(audio)
    if res == "":
        logger.info("[PASS] IT-03: Groq API failure (401/429) handled gracefully.")
    else:
        logger.error("[FAIL] IT-03: Groq API failure threw exception or returned data.")
        
    logger.info("\n=== PT-03: PEAK RAM CHECK ===")
    mem = psutil.virtual_memory()
    used_gb = mem.used / (1024**3)
    total_gb = mem.total / (1024**3)
    if used_gb < 13.0:
        logger.info(f"[PASS] PT-03: Current RAM used: {used_gb:.1f}GB / {total_gb:.1f}GB")
    else:
        logger.warning(f"[WARN] PT-03: High RAM usage: {used_gb:.1f}GB. Close to paging limit.")

if __name__ == "__main__":
    run_phase_0()
    run_phase_1()
    run_phase_2()
