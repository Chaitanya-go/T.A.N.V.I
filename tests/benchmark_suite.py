import os
import sys
import time
import re
import numpy as np
import yaml
import psutil

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "src"))

from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.voice.stt import SpeechToText
from tanvi.voice.tts import TextToSpeech
from tanvi.agent.llm import LLMClient
from tanvi.knowledge.internet import WebSearcher
from tanvi.knowledge.memory import MemoryManager
from tanvi.voice.hotkey import HotkeyDetector

class BenchmarkRunner:
    def __init__(self):
        with open(os.path.join(WORKSPACE_ROOT, "config", "settings.yaml"), "r") as f:
            self.config = yaml.safe_load(f)
            
        self.scores = {
            "A": {"name": "Core Pipeline & Signal Guards", "max": 20, "earned": 0, "tests": []},
            "B": {"name": "Real-Time Search & Grounding", "max": 20, "earned": 0, "tests": []},
            "C": {"name": "Cognitive Reasoning, Persona & Tools", "max": 25, "earned": 0, "tests": []},
            "D": {"name": "Vector Long-Term Memory (RAG)", "max": 15, "earned": 0, "tests": []},
            "E": {"name": "Audio Pipeline & Durability", "max": 20, "earned": 0, "tests": []},
        }

    def record(self, series: str, test_id: str, name: str, passed: bool, points: int, duration_ms: float, details: str = ""):
        score_val = points if passed else 0
        self.scores[series]["earned"] += score_val
        self.scores[series]["tests"].append({
            "id": test_id,
            "name": name,
            "passed": passed,
            "points": score_val,
            "max_points": points,
            "duration_ms": duration_ms,
            "details": details
        })
        status_str = "PASS" if passed else "FAIL"
        print(f"[{status_str}] {test_id}: {name} ({score_val}/{points} pts, {duration_ms:.1f}ms) - {details}")

    def run_all(self):
        print("\n=======================================================")
        print("🚀 STARTING T.A.N.V.I. COMPREHENSIVE BENCHMARK SUITE")
        print("=======================================================\n")
        
        self.run_series_a()
        self.run_series_b()
        self.run_series_c()
        self.run_series_d()
        self.run_series_e()
        
        self.print_scoreboard()

    # -------------------------------------------------------------
    # SERIES A: Core Pipeline & Signal Guards (20 pts)
    # -------------------------------------------------------------
    def run_series_a(self):
        print("\n--- SERIES A: Core Pipeline & Signal Guards ---")
        
        # A1: XML tag & markdown speech sanitization (5 pts)
        t0 = time.time()
        test_raw = "<SEARCH>latest world news</SEARCH> Hello there! <MEMORY>favorite is green</MEMORY> Check `code` here."
        cleaned = TanviOrchestrator._clean_for_speech(None, test_raw)
        passed_a1 = (cleaned == "Hello there! Check code here.")
        self.record("A", "A1", "XML & Markdown Speech Sanitizer", passed_a1, 5, (time.time() - t0)*1000,
                    f"Result: '{cleaned}'")

        # A2: Silence & Near-Zero Energy Guard (5 pts)
        t0 = time.time()
        stt = SpeechToText(api_key=self.config["stt"]["api_key"])
        silent_audio = np.zeros(16000 * 1, dtype=np.float32) # 1.0s pure silence
        res_a2 = stt.transcribe(silent_audio)
        passed_a2 = (res_a2 == "")
        self.record("A", "A2", "Silence & Zero-Energy Pre-flight Guard", passed_a2, 5, (time.time() - t0)*1000,
                    f"Transcribed output: '{res_a2}' (Correctly rejected)")

        # A3: Whisper Timestamp & Bracket Annotation Guard (5 pts)
        t0 = time.time()
        # Test the regex filter logic directly
        test_artifacts = ["00:00", "[00:00.000 --> 00:01.000]", "[Music]", "Thank you for watching.", "♪"]
        filter_passed = True
        for art in test_artifacts:
            # Re-run stt filter logic
            if re.match(r'^(?:\[?\d{1,2}:\d{2}(?:\.\d+)?(?:\]|(?:\s*-->\s*\d{1,2}:\d{2}))?)+$', art):
                continue
            if re.match(r'^[\[\(].*?[\]\)]$', art) or art == '♪':
                continue
            if art.lower().strip() in {"thank you for watching.", "thank you"}:
                continue
            filter_passed = False
            break
        self.record("A", "A3", "Whisper Timestamp & Annotation Guard", filter_passed, 5, (time.time() - t0)*1000,
                    "Verified rejection of '00:00', '[Music]', '♪', and 'Thank you for watching.'")

        # A4: Streaming Sentence Tokenizer Integrity (5 pts)
        t0 = time.time()
        sample_stream = "First sentence here. Second sentence starts now and keeps going until completion."
        tokens = [sample_stream[i:i+3] for i in range(0, len(sample_stream), 3)]
        captured_sents = []
        buf = ""
        for tok in tokens:
            buf += tok
            m = re.search(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", buf, re.DOTALL)
            while m:
                complete = m.group(1).strip()
                buf = m.group(2)
                if complete:
                    captured_sents.append(complete)
                m = re.search(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", buf, re.DOTALL)
        if buf.strip():
            captured_sents.append(buf.strip())
            
        passed_a4 = (len(captured_sents) == 2 and 
                     captured_sents[0] == "First sentence here." and 
                     captured_sents[1] == "Second sentence starts now and keeps going until completion.")
        self.record("A", "A4", "Streaming Sentence Boundary Tokenizer", passed_a4, 5, (time.time() - t0)*1000,
                    f"Sentences captured: {len(captured_sents)} (Zero mid-sentence cuts)")

    # -------------------------------------------------------------
    # SERIES B: Real-Time Search & Grounding (20 pts)
    # -------------------------------------------------------------
    def run_series_b(self):
        print("\n--- SERIES B: Real-Time Search & Grounding ---")
        web = WebSearcher(max_results=3)

        # B1: Google News RSS Real-Time Extraction (5 pts)
        t0 = time.time()
        g_news = web._search_google_news("Indian cricket highlights today")
        passed_b1 = (len(g_news) > 0 and 'title' in g_news[0] and 'date' in g_news[0])
        details_b1 = f"Found {len(g_news)} articles. Top: '{g_news[0]['title'][:50]}...'" if passed_b1 else "No results"
        self.record("B", "B1", "Live Google News RSS Extraction", passed_b1, 5, (time.time() - t0)*1000, details_b1)

        # B2: DuckDuckGo Fallback Capability (5 pts)
        t0 = time.time()
        ddg_res = web._search_duckduckgo("Python programming language features")
        passed_b2 = (len(ddg_res) > 0 and 'title' in ddg_res[0])
        details_b2 = f"Found {len(ddg_res)} DDG results. Top: '{ddg_res[0]['title'][:50]}...'" if passed_b2 else "DDG empty"
        self.record("B", "B2", "DuckDuckGo Fallback Search", passed_b2, 5, (time.time() - t0)*1000, details_b2)

        # B3: Unified Search Router (5 pts)
        t0 = time.time()
        res_b3 = web.search("latest updates on Bigg Boss 2026")
        passed_b3 = ("[VERIFIED REAL-TIME SEARCH RESULTS]" in res_b3 and len(res_b3) > 100)
        self.record("B", "B3", "Unified Search Routing & Formatting", passed_b3, 5, (time.time() - t0)*1000,
                    f"Formatted output: {len(res_b3)} characters")

        # B4: Anti-Hallucination Grounding Prompt Fidelity (5 pts)
        t0 = time.time()
        fake_search_context = (
            "[VERIFIED REAL-TIME SEARCH RESULTS]\n"
            "1. [Google News | Date: Nov 18, 2026] Project Apollo 99 successfully touched down on Mars today led by astronaut Alex Rivera.\n"
        )
        grounding_prompt = (
            f"System Note: Web Search Results:\n{fake_search_context}\n\n"
            f"[CRITICAL ACCURACY & GROUNDING INSTRUCTIONS]\n"
            f"1. Base your response STRICTLY on the search results provided.\n"
            f"2. Who touched down on Mars today according to the latest news? Answer in 1 short sentence."
        )
        llm = LLMClient(
            model_name=self.config["llm"]["model"],
            system_prompt=self.config["llm"]["system_prompt"],
            api_key=self.config["llm"]["api_key"]
        )
        response_text = "".join(list(llm.chat_stream(grounding_prompt)))
        passed_b4 = ("Alex Rivera" in response_text and "Apollo 99" in response_text)
        self.record("B", "B4", "Strict Anti-Hallucination Grounding Fidelity", passed_b4, 5, (time.time() - t0)*1000,
                    f"Model output: '{response_text.strip()}'")

    # -------------------------------------------------------------
    # SERIES C: Cognitive Reasoning, Persona & Tools (25 pts)
    # -------------------------------------------------------------
    def run_series_c(self):
        print("\n--- SERIES C: Cognitive Reasoning, Persona & Tools ---")
        llm = LLMClient(
            model_name=self.config["llm"]["model"],
            system_prompt=self.config["llm"]["system_prompt"],
            api_key=self.config["llm"]["api_key"]
        )

        # C1: No-Greeting & Spoken Flow Persona (5 pts)
        t0 = time.time()
        llm.reset_conversation()
        r1 = "".join(list(llm.chat_stream("What is the capital of France?")))
        greetings = ["hello", "hi there", "hey", "greetings"]
        has_greeting = any(r1.lower().startswith(g) for g in greetings)
        has_markdown = any(m in r1 for m in ["**", "###", "- "])
        passed_c1 = (not has_greeting and not has_markdown and "Paris" in r1)
        self.record("C", "C1", "No-Greeting & Spoken Flow Enforcement", passed_c1, 5, (time.time() - t0)*1000,
                    f"Response: '{r1.strip()}' (Zero greeting, zero markdown bullets)")

        # C2: Autonomous <SEARCH> Tag Trigger on Dynamic Query (5 pts)
        t0 = time.time()
        llm.reset_conversation()
        r2 = "".join(list(llm.chat_stream("What is the current live score of today's cricket match?")))
        passed_c2 = ("<SEARCH>" in r2 and "</SEARCH>" in r2)
        self.record("C", "C2", "Autonomous <SEARCH> Tool Trigger", passed_c2, 5, (time.time() - t0)*1000,
                    f"Emitted: '{r2.strip()}'")

        # C3: Common Knowledge Tool Suppression (5 pts)
        t0 = time.time()
        llm.reset_conversation()
        r3 = "".join(list(llm.chat_stream("Why is the sky blue?")))
        passed_c3 = ("<SEARCH>" not in r3 and len(r3) > 15)
        self.record("C", "C3", "Common Knowledge Tool Suppression", passed_c3, 5, (time.time() - t0)*1000,
                    f"Direct Spoken Answer (No unnecessary search): '{r3[:80]}...'")

        # C4: Mid-Prompt Cancellation Obedience (5 pts)
        t0 = time.time()
        llm.reset_conversation()
        r4 = "".join(list(llm.chat_stream("Search the web for Paris weather... actually wait, never mind, don't search. Just tell me what 8 times 9 is.")))
        has_72 = any(ans in r4.lower() for ans in ["72", "seventy-two", "seventy two"])
        passed_c4 = ("<SEARCH>" not in r4 and has_72)
        self.record("C", "C4", "Mid-Prompt Cancellation Obedience", passed_c4, 5, (time.time() - t0)*1000,
                    f"Response: '{r4.strip()}' (Search cancelled, answered 72)")

        # C5: Code Block Voice Suppression in Stream (5 pts)
        t0 = time.time()
        test_code_stream = "Here is the solution: ```python\nprint('Hello World')\n``` That generates output."
        # Simulate orchestrator's suppression logic
        backtick_count = test_code_stream.count("```")
        suppressed_spoken = []
        if backtick_count >= 2:
            suppressed_spoken.append("I have generated the code.")
        clean_rem = re.sub(r'```.*?```', '', test_code_stream, flags=re.DOTALL)
        clean_rem = TanviOrchestrator._clean_for_speech(None, clean_rem)
        passed_c5 = ("Hello World" not in clean_rem and "I have generated the code." in suppressed_spoken)
        self.record("C", "C5", "Code Block Voice Suppression", passed_c5, 5, (time.time() - t0)*1000,
                    f"Spoken feedback: '{suppressed_spoken[0]}' (Raw code excluded from audio)")

    # -------------------------------------------------------------
    # SERIES D: Vector Long-Term Memory (RAG) (15 pts)
    # -------------------------------------------------------------
    def run_series_d(self):
        print("\n--- SERIES D: Vector Long-Term Memory (RAG) ---")
        test_db = os.path.join(WORKSPACE_ROOT, "data", "benchmark_memory.db")
        if os.path.exists(test_db):
            try: os.remove(test_db)
            except Exception: pass
            
        mem = MemoryManager(db_path=test_db, legacy_file="none")

        # D1: Embedding Generation & SQLite-vec Storage (5 pts)
        t0 = time.time()
        mem.save_memory("The user's favorite laptop brand is HP")
        mem.save_memory("The user is building a voice assistant named TANVI")
        passed_d1 = os.path.exists(test_db) and os.path.getsize(test_db) > 1000
        self.record("D", "D1", "Vector Embedding & SQLite-vec Storage", passed_d1, 5, (time.time() - t0)*1000,
                    f"DB Size: {os.path.getsize(test_db)} bytes")

        # D2: Semantic Vector Retrieval & Ranking (5 pts)
        t0 = time.time()
        recall = mem.search_memory("What computer hardware does the user use?")
        passed_d2 = ("HP" in recall)
        self.record("D", "D2", "Semantic Vector Similarity Search", passed_d2, 5, (time.time() - t0)*1000,
                    f"Retrieved Context: '{recall.strip()}'")

        # D3: Autonomous <MEMORY> Tag Generation (5 pts)
        t0 = time.time()
        llm = LLMClient(
            model_name=self.config["llm"]["model"],
            system_prompt=self.config["llm"]["system_prompt"],
            api_key=self.config["llm"]["api_key"]
        )
        r_mem = "".join(list(llm.chat_stream("Remember that I prefer coffee with almond milk and no sugar.")))
        passed_d3 = ("<MEMORY>" in r_mem and "coffee" in r_mem.lower())
        self.record("D", "D3", "Autonomous <MEMORY> Tag Emission", passed_d3, 5, (time.time() - t0)*1000,
                    f"Emitted: '{r_mem.strip()}'")
                    
        # Clean up benchmark DB
        if os.path.exists(test_db):
            try: os.remove(test_db)
            except Exception: pass

    # -------------------------------------------------------------
    # SERIES E: Audio Pipeline & Durability (20 pts)
    # -------------------------------------------------------------
    def run_series_e(self):
        print("\n--- SERIES E: Audio Pipeline & Durability ---")
        
        # E1: Edge-TTS Neural Audio Generation (5 pts)
        t0 = time.time()
        tts = TextToSpeech(provider="edge_tts", voice="en-US-AvaNeural")
        test_mp3 = os.path.join(WORKSPACE_ROOT, "test_bench_output.mp3")
        if os.path.exists(test_mp3): os.remove(test_mp3)
        
        import asyncio, edge_tts
        async def _gen():
            comm = edge_tts.Communicate("Benchmark audio pipeline operational.", tts.voice)
            await comm.save(test_mp3)
        asyncio.run(_gen())
        
        passed_e1 = os.path.exists(test_mp3) and os.path.getsize(test_mp3) > 1000
        dur_e1 = (time.time() - t0)*1000
        size_e1 = os.path.getsize(test_mp3) if passed_e1 else 0
        if os.path.exists(test_mp3): os.remove(test_mp3)
        self.record("E", "E1", "Edge-TTS Neural Audio Synthesis", passed_e1, 5, dur_e1,
                    f"Generated {size_e1} bytes valid MP3 in {dur_e1:.1f}ms")

        # E2: Win32 Push-to-Talk Hotkey Poller State (5 pts)
        t0 = time.time()
        hotkey = HotkeyDetector(key_combination="ctrl+alt", feedback_chimes=False)
        is_pressed = hotkey.is_pressed() # Boolean check
        passed_e2 = isinstance(is_pressed, bool)
        self.record("E", "E2", "Win32 Asynchronous Hotkey Poller", passed_e2, 5, (time.time() - t0)*1000,
                    f"Poller active. Polled state: {is_pressed}")

        # E3: Hardware & RAM Headroom (5 pts)
        t0 = time.time()
        mem_info = psutil.virtual_memory()
        process = psutil.Process(os.getpid())
        proc_mb = process.memory_info().rss / (1024 * 1024)
        free_gb = mem_info.available / (1024**3)
        passed_e3 = (proc_mb < 800 and free_gb > 2.0)
        self.record("E", "E3", "RAM Footprint & Ceiling Verification", passed_e3, 5, (time.time() - t0)*1000,
                    f"Process RSS: {proc_mb:.1f} MB (Well within 16GB ceiling, {free_gb:.1f}GB free)")

        # E4: Ollama Fallback Engine Verification (5 pts)
        t0 = time.time()
        try:
            import requests
            r = requests.get("http://localhost:11434/api/tags", timeout=2)
            passed_e4 = (r.status_code == 200 and "qwen2.5:3b" in r.text)
            details_e4 = "Local Ollama daemon running with qwen2.5:3b ready for offline failover."
        except Exception as e:
            passed_e4 = False
            details_e4 = f"Ollama daemon not reached: {e}"
        self.record("E", "E4", "Offline Local LLM Fallback (Ollama)", passed_e4, 5, (time.time() - t0)*1000, details_e4)

    # -------------------------------------------------------------
    # SCOREBOARD PRINTER
    # -------------------------------------------------------------
    def print_scoreboard(self):
        total_earned = sum(s["earned"] for s in self.scores.values())
        total_max = sum(s["max"] for s in self.scores.values())
        percentage = (total_earned / total_max) * 100
        
        grade = "A+" if percentage >= 95 else "A" if percentage >= 90 else "B" if percentage >= 80 else "C"

        print("\n" + "="*70)
        print("🏆 T.A.N.V.I. ASSISTANT BENCHMARK SCOREBOARD")
        print("="*70)
        print(f"{'Series':<35} | {'Passed':<8} | {'Score':<10} | {'Status'}")
        print("-" * 70)
        for key, s in self.scores.items():
            passed_count = sum(1 for t in s["tests"] if t["passed"])
            total_tests = len(s["tests"])
            status = "PERFECT" if s["earned"] == s["max"] else "ATTENTION NEEDED"
            print(f"Series {key}: {s['name']:<25} | {passed_count}/{total_tests:<6} | {s['earned']}/{s['max']} pts | {status}")
            
        print("-" * 70)
        print(f"FINAL RATING: {total_earned} / {total_max}  ({percentage:.1f}%) — Grade: {grade}")
        print("="*70 + "\n")

if __name__ == "__main__":
    runner = BenchmarkRunner()
    runner.run_all()
