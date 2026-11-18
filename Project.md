# T.A.N.V.I. Project Knowledge Base

**T.A.N.V.I.** (Technological Autonomous Neural Virtual Intelligence)
*This file serves as the core memory for the project. Any AI assistant joining this project must read this file first to understand the context, constraints, and current state of the codebase.*

---

## 1. Project Identity & Personality
- **Role:** Personal AI Assistant running locally on a laptop.
- **Personality:** Friendly, casual, smart, and honest. Acts like a genuine friend who will politely correct the user if they are wrong, rather than being a subservient "yes-bot".
- **Interaction Style:** Voice-first (wake word activated). Responses should be brief (1-3 sentences) optimized for spoken audio, unless explicitly asked for detailed explanations.

## 2. Hardware Constraints & Rules
- **Target Machine:** HP ProBook 440 G8 — Intel Core i7 (11th Gen), 16GB RAM, no dedicated GPU.
- **Rule #1 (The RAM Ceiling):** Max 16GB RAM available. Memory management is critical. The LLM and TTS must leave enough headroom for the OS and other modules.
- **Rule #2 (CPU Only):** No GPU acceleration available. All inference (LLM, STT, TTS, Wake Word) runs on the CPU. AVX2/AVX-512 optimizations should be prioritized.
- **Rule #3 (Pragmatic Processing):** While local execution is preferred for privacy, the system is allowed to use free, low-latency Cloud APIs (like Groq for STT) to bypass the lack of a GPU and ensure a completely smooth user experience.

## 3. Tech Stack
| Component | Library/Tool | Notes |
| :--- | :--- | :--- |
| **Activation** | `modules/hotkey.py` | Wispr Flow-style Hold-to-Talk (`Ctrl + Alt`). Eliminates false wakeups & cutoffs. |
| **Wake Word** | `openWakeWord` | Optional hands-free "Hey TANVI" model (fallback/hybrid mode). |
| **Speech-to-Text** | `Groq API` | `whisper-large-v3-turbo`. Cloud API used for instant dictation. |
| **LLM / Brain** | `Google Gemini API` | `gemini-3.5-flash-lite`. Frontier-level intelligence, streaming tokens, with local Ollama fallback. |
| **Text-to-Speech**| `modules/tts.py` | Ultra-realistic voices via Edge-TTS (`en-US-AvaNeural`, `en-IN-NeerjaExpressiveNeural`). 100% free, zero credit card, zero cloud billing. |
| **Web Search** | `modules/internet.py` | Multi-strategy search: Google News RSS (real-time timestamped news from Google, free, no keys needed), Tavily AI Search (optional AI-synthesized answer mode), and DuckDuckGo fallback. |
| **Vision / Eyes** | `modules/vision.py` | Real-time desktop screen capture via Win32 `OpenInputDesktop` & `Pillow` streamed directly to Gemini 3.5 Flash Lite multimodal vision. |
| **Audio I/O** | `sounddevice` / `wave` | Microphone and speaker control in Python. |
| **Memory** | `sqlite-vec` / `fastembed` | Phase 2 vector database for RAG (Retrieval-Augmented Generation). |

*Future Phases Stack:* `PyMuPDF`, `Docling`, `sqlite-vec` + `fastembed`, `uiautomation`, `pywinauto`, `MediaPipe`, `YOLO11-nano`, `KDE Connect`.

## 4. Architecture
TANVI operates on an **Event-Driven State Machine** within `core/orchestrator.py`:
1. **READY:** Waits for user trigger. In default `push_to_talk` mode, monitors `Ctrl + Alt` (zero-CPU poll via Win32 API).
2. **RECORDING (Hold-to-Talk):** User holds `Ctrl + Alt`. TANVI plays an instant soft chirp (660->880Hz) to signal ears are open. Buffers mic audio continuously for as long as keys are held. Users can pause, think, or breathe without getting cut off.
3. **TRANSCRIBING:** On key release, plays a soft stop chirp (880->440Hz), stops mic, appends a 150ms trailing buffer to avoid clipped consonants, and POSTs audio to Groq Whisper for ~250ms transcription.
4. **AGENTIC LOOP:** Passes prompt to Ollama (`qwen2.5:3b`) with relevant long-term memory context. Streams tokens. Executes tools (`<SEARCH>`, `<MEMORY>`) if needed.
5. **SPEAKING:** Non-tool text is synthesized via `Kokoro TTS` (INT8) in a background thread queue, providing gapless playback. Returns to READY.

## 5. Current State & Progress
**Active Phase:** Voice UX & Reliability Refinements
**Current Status:** Replaced error-prone acoustic wake words with a Wispr Flow-style Hold-to-Talk activation system (`Ctrl + Alt`). False triggers are reduced to 0% and mid-sentence cutoffs are eliminated. All core systems (Groq STT, `qwen2.5:3b`, Kokoro INT8, SQLite-vec Memory, Web Search) pass all unit and integration tests.

**Completed:**
- [x] Push-to-Talk / Hold-to-Talk engine (`modules/hotkey.py`) with zero-latency audio chimes and Win32 key polling.
- [x] Push-to-Talk stream recording with trailing consonant post-roll (`modules/stt.py`).
- [x] Orchestrator integration supporting `push_to_talk`, `wake_word`, and `hybrid` modes.
- [x] Brain upgrade to Google Gemini Cloud API (`gemini-3.5-flash-lite`) with local Ollama fallback.
- [x] Web Search overhaul: Real-time Google News RSS + Tavily AI search mode + strict anti-hallucination grounding prompt.
- [x] Text-to-Speech upgrade to high-fidelity Edge-TTS (`en-US-AvaNeural`) with ₹0 budget (no GCP billing or credit cards needed).
- [x] Long-Term Memory (Phase 2): `sqlite-vec` + `fastembed` with temporal timestamps.
- [x] Published project to GitHub: [https://github.com/Chaitanya-go/T.A.N.V.I.git](https://github.com/Chaitanya-go/T.A.N.V.I.git) with protected API keys and clean documentation.
- [x] Screen Vision (Phase 3): Multimodal screen capture (`modules/vision.py`) enabling TANVI to see, explain, and debug whatever is on your desktop in real-time.

**Pending (Phase 3 - Desktop, Control & Voice):**
- [ ] System Control (`modules/system_control.py`): Replace fragile pixel-clicking with `uiautomation` and `pywin32` for robust Windows OS interactions.
- [ ] Document Reader (`modules/documents.py`): Implement `PyMuPDF` and `Docling` for parsing PDFs and Word documents into Markdown.
- [ ] Custom Voice Clone: RVC pipeline for `Tanvi_200e_2000s.pth`.
- [ ] Mobile Integration: Script KDE Connect CLI for notifications and clipboard sync.

## 6. Directory Structure
```text
T.A.N.V.I/
├── config/settings.yaml
├── core/orchestrator.py
├── modules/ (wake_word.py, stt.py, llm.py, tts.py)
├── utils/ (audio.py, logger.py)
├── models/ (hey_tanvi.onnx, etc.)
├── Project.md (This file)
├── requirements.txt
└── main.py
```
