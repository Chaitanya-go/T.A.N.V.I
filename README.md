# T.A.N.V.I. (Technological Autonomous Neural Virtual Intelligence)

T.A.N.V.I. is a Windows-first, voice-driven desktop AI assistant built in Python. It combines Hold-to-Talk / Wake-Word voice interaction, pipelined neural speech, screen vision, Windows UI Automation (UIA), local vision grounding, and strict code-enforced safety controls.

---

## Key Capabilities

* **Voice Pipeline (`modules/stt.py`, `modules/tts.py`, `modules/hotkey.py`):**
  * Wispr-style Hold-to-Talk (`Ctrl+Alt`) with an always-open rolling pre-roll mic buffer (`220ms`) and chime suppression so initial words aren't clipped, plus optional `openWakeWord` hands-free mode.
  * Pipelined Neural TTS (synthesizes upcoming chunks ahead of Windows MCI playback) with `<5ms` voice barge-in and graceful chunking instead of silent truncation.
  * Groq Whisper (`whisper-large-v3`) transcription with local `faster-whisper` offline fallback.
* **Unified Closed-Loop Engine & Native Function Calling (`core/orchestrator.py`, `modules/llm.py`):**
  * Single unified turn engine shared across voice runs and headless tests.
  * Native JSON-schema tool declarations generated directly from `ActionRegistry` (`modules/action_registry.py`) for Google Gemini and local Ollama (`qwen2.5`), with legacy tag fallback.
* **Modular Desktop Automation (`modules/hands_pkg/`, `modules/uia_controller.py`, `modules/local_vision.py`):**
  * Domain-split modules (`apps`, `input_ctrl`, `files`, `documents`, `messaging`, `system`) with `@action` metadata decorators.
  * 3-Tier GUI execution: Win32 native keys/APIs -> Windows UI Automation (`@eN` control discovery & background invocation) -> Local Vision (`moondream` via Ollama) coordinate grounding.
  * Smart PDF/Word reading (`PyMuPDF` + `RapidOCR` for scanned pages + `python-docx` generation) and non-destructive Windows Recycle Bin file deletion.
* **Desktop Safety & HUD (`modules/hud.py`, `modules/safety_judge.py`, `modules/hotkey.py`):**
  * **Floating Status Pill HUD & Click-Through Target Overlay (`TanviHUD`):** Non-focus-stealing `tkinter` status indicator (`ready`, `listening`, `thinking`, `acting`, `speaking`, `permission`, `dry_run`, `aborted`) and coordinate highlight reticle.
  * **Fail-Closed `SafetyJudge` & Taint Guard:** Unknown actions fail closed; shells/scripts/executables (`.bat`, `.exe`, `.lnk`, `powershell -Command`), dangerous hotkeys (`win+r`, `ctrl+enter`), and high-risk UI click targets require explicit confirmation. Untrusted file/web/screen content taints the turn so subsequent mutating actions require confirmation.
  * **Strict Expiring Permissions & Safe WhatsApp Verify:** Confirmations expire after `45s` by default, ignore unrelated utterances, require UIA recipient verification before WhatsApp sends, and protect project/system files against both deletes and overwrites.
  * **Dry-Run Preview Mode & Double-`Esc` Panic Switch:** Say `"Enable dry run"` to preview actions/highlights without side effects, or double-tap `Esc` anytime to abort mid-stream and release stuck modifier keys.
* **Semantic Long-Term Memory (`modules/memory.py`):**
  * Local `sqlite-vec` + `FastEmbed` (`BAAI/bge-small-en-v1.5`) vector storage with automatic contradiction replacement and `forget_memory` support.

---

## Privacy & Data Flow (Honest Disclosure)

By default, T.A.N.V.I. uses a hybrid cloud + local architecture for speed on CPU-only laptops:
* **Speech-to-Text (`modules/stt.py`):** Captured mic audio is sent to **Groq Whisper** unless offline/missing key, in which case local `faster-whisper` runs on-device.
* **Reasoning & Screen Vision (`modules/llm.py`, `modules/vision.py`):** Prompts, retrieved memory snippets, extracted file text, and explicit screen captures are sent to **Google Gemini** when `llm.provider: "gemini"` (or kept 100% local when set to `llm.provider: "ollama"`). Screen capture is triggered only on explicit screen queries or `capture_screen`.
* **Text-to-Speech (`modules/tts.py`):** Spoken replies are synthesized by **Microsoft Edge-TTS** (or optional Google Cloud TTS).
* **Local Persistence (`data/`):** Vector memories (`data/memory.db`), rotating diagnostics (`data/logs/tanvi.log`), and conversation logs (`data/chat_history.jsonl`) are stored locally. Conversation logging and retention days are configurable in `settings.yaml` under `privacy.persist_chat_history` and `privacy.chat_history_retention_days`.

---

## Setup & Running

### 1. Clone & Install (Windows)
```powershell
git clone https://github.com/Chaitanya-go/T.A.N.V.I.git
cd T.A.N.V.I
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Secrets Safely
Copy the template to `config/settings.yaml` (git-ignored) and configure your keys, or export environment variables (`GEMINI_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`):
```powershell
Copy-Item config/settings.example.yaml config/settings.yaml
```

### 3. Run T.A.N.V.I.
```powershell
python main.py
```

### 4. Run Tests
Offline unit & security regression tests (also run in GitHub Actions on `windows-latest`):
```powershell
python -m pytest -m "not live" -v
```
Live desktop / Ollama / cloud integration tests (requires active Windows UI / services):
```powershell
python -m pytest -m live -v
```

---

## License

Released under the [MIT License](LICENSE).
