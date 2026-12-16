# T.A.N.V.I. Project Knowledge Base

**T.A.N.V.I.** (Technological Autonomous Neural Virtual Intelligence)
*Core engineering reference describing architecture, constraints, security invariants, and current implementation state.*

---

## 1. Project Identity & Personality
- **Role:** Personal voice + desktop AI assistant for Windows.
- **Personality:** Friendly, direct, honest, concise spoken replies (no markdown clutter).

## 2. Hardware Constraints & Design Principles
- **Target Baseline:** Windows 11 laptop, CPU-only or modest RAM (`<= 16GB`).
- **Config Validation & Root Anchoring:** `utils/config.py` validates `config/settings.yaml` via Pydantic (`TanviConfig`), supports `GEMINI_API_KEY` / `GROQ_API_KEY` / `TAVILY_API_KEY` env overrides, and anchors all project/protected paths to `PROJECT_ROOT` (`Path(__file__).resolve()`), never `os.getcwd()`.

## 3. Tech Stack
| Component | Module | Notes |
| :--- | :--- | :--- |
| **Activation & Panic** | `modules/hotkey.py` | Hold-to-Talk (`Ctrl+Alt`) + Double-`Esc` `PanicMonitor` emergency stop |
| **Wake Word** | `modules/wake_word.py` | Optional `openWakeWord` `.onnx` models |
| **Speech-to-Text** | `modules/stt.py` | Always-open rolling ring buffer + Groq Whisper + local `faster-whisper` fallback |
| **LLM / Brain** | `modules/llm.py` | Google Gemini + Ollama (`qwen2.5:3b`) fallback with native JSON-schema function calling |
| **Text-to-Speech** | `modules/tts.py` | Pipelined synthesis/playback via Edge-TTS (optional GCP TTS), sentence chunking, `<5ms` interrupt |
| **HUD Overlay** | `modules/hud.py` | Non-activating `tkinter` status pill + click-through target highlight overlay |
| **Action Registry & Safety** | `modules/action_registry.py`, `modules/safety_judge.py` | Single `@action` registry, fail-closed `SafetyJudge`, taint tracking, dry-run mode |
| **Desktop Hands** | `modules/hands_pkg/` (`apps`, `input_ctrl`, `files`, `documents`, `messaging`, `system`) | Domain-split Win32 + Windows UIA (`modules/uia_controller.py`) + Local Vision (`modules/local_vision.py`) |
| **Documents & OCR** | `modules/hands_pkg/files.py`, `documents.py` | `PyMuPDF` + `RapidOCR` scanned PDF fallback + `python-docx` reports |
| **Memory** | `modules/memory.py` | `sqlite-vec` + `FastEmbed` (`BAAI/bge-small-en-v1.5`) with contradiction replacement & forget |
| **Logging** | `utils/logger.py` | Console + rotating file logs (`data/logs/tanvi.log`), unified root handler |

## 4. Architecture & Security Invariants
1. **Single Turn Engine:** `TanviOrchestrator._run_turn_engine()` in `core/orchestrator.py` drives both voice (`run()`) and headless (`process_text_turn()`) flows identically.
2. **Fail-Closed Gate:** Unregistered tools, shells/arguments (`open_app: powershell | ...`), dangerous file extensions (`.exe`, `.bat`, `.lnk`), fuzzy file opens, dangerous hotkeys (`win+r`, `ctrl+enter`), and high-risk UI clicks require confirmation.
3. **Taint Propagation:** Any turn ingesting external files, web results, or screenshots marks the turn tainted so state-changing actions (including follow-up actions after `read_file`) require explicit user approval.
4. **Expiring Strict Permissions:** Pending permissions expire after `permission_ttl_seconds` (45s), require short pure confirmations, restrict folder rewrites strictly to write actions, and verify WhatsApp window/recipient via UIA before sending.

## 5. Completed Milestones
- [x] Hold-to-Talk + rolling pre-roll mic ring buffer & chime suppression
- [x] Pipelined Edge-TTS synthesis/playback & thread-safe state locking
- [x] Unified turn engine + native JSON-schema function calling (Gemini & Ollama)
- [x] Modular `hands_pkg` split + `@action` single source-of-truth registry
- [x] Windows UI Automation (`uia_controller.py`) + `PyMuPDF` / `RapidOCR` document extraction
- [x] Wispr-style floating HUD pill (`hud.py`), Double-`Esc` `PanicMonitor`, `SafetyJudge`, Dry-Run preview
- [x] Security hardening (taint tracking, permission TTL/strict matching, launcher/extension/hotkey gating, WhatsApp UIA verify, protected `write_file` & `PROJECT_ROOT` anchoring)
- [x] Unified `tests/` suite (`pytest -m "not live"`) + Windows GitHub Actions CI
