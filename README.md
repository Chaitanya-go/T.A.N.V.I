# T.A.N.V.I. (Technological Autonomous Neural Virtual Intelligence)

T.A.N.V.I. is a Windows-first, voice-driven desktop AI assistant built in Python. It combines Hold-to-Talk / Wake-Word voice interaction, pipelined neural speech, screen vision, Windows UI Automation (UIA), local vision grounding, and strict code-enforced safety controls.

---

## Key Capabilities

* **Voice Pipeline (`src/tanvi/voice/stt.py`, `src/tanvi/voice/tts.py`, `src/tanvi/voice/hotkey.py`):**
  * Wispr-style Hold-to-Talk (`Ctrl+Alt`) with an always-open rolling pre-roll mic buffer (`220ms`) and chime suppression so initial words aren't clipped, plus optional `openWakeWord` hands-free mode.
  * Pipelined Neural TTS (synthesizes upcoming chunks ahead of Windows MCI playback) with `<5ms` voice barge-in and graceful chunking instead of silent truncation.
  * Groq Whisper (`whisper-large-v3`) transcription with local `faster-whisper` offline fallback.
* **Unified Closed-Loop Engine & Native Function Calling (`src/tanvi/agent/orchestrator.py`, `src/tanvi/agent/llm.py`):**
  * Single unified turn engine shared across voice runs and headless tests.
  * Native JSON-schema tool declarations generated directly from `ActionRegistry` (`src/tanvi/actions/registry.py`) for Google Gemini and local Ollama (`qwen2.5`), with legacy tag fallback.
* **Modular Desktop Automation (`src/tanvi/actions/`, `src/tanvi/perception/uia.py`, `src/tanvi/perception/local_vision.py`):**
  * Domain-split modules (`apps`, `input_ctrl`, `files`, `documents`, `messaging`, `system`) with `@action` metadata decorators.
  * 3-Tier GUI execution: Win32 native keys/APIs -> Windows UI Automation (`@eN` control discovery & background invocation) -> Local Vision (`moondream` via Ollama) coordinate grounding.
  * Smart PDF/Word reading (`PyMuPDF` + `RapidOCR` for scanned pages + `python-docx` generation) and non-destructive Windows Recycle Bin file deletion.
* **Desktop Safety & HUD (`src/tanvi/ui/hud.py`, `src/tanvi/safety/judge.py`, `src/tanvi/voice/hotkey.py`):**
  * **Floating Status Pill HUD & Click-Through Target Overlay (`TanviHUD`):** Non-focus-stealing `tkinter` status indicator (`ready`, `listening`, `thinking`, `acting`, `speaking`, `permission`, `dry_run`, `aborted`) and coordinate highlight reticle.
  * **Fail-Closed `SafetyJudge` & Taint Guard:** Unknown actions fail closed; shells/scripts/executables (`.bat`, `.exe`, `.lnk`, `powershell -Command`), dangerous hotkeys (`win+r`, `ctrl+enter`), and high-risk UI click targets require explicit confirmation. Untrusted file/web/screen content taints the turn so subsequent mutating actions require confirmation.
  * **Strict Expiring Permissions & Safe WhatsApp Verify:** Confirmations expire after `45s` by default, ignore unrelated utterances, require UIA recipient verification before WhatsApp sends, and protect project/system files against both deletes and overwrites.
  * **Dry-Run Preview Mode & Double-`Esc` Panic Switch:** Say `"Enable dry run"` to preview actions/highlights without side effects, or double-tap `Esc` anytime to abort mid-stream and release stuck modifier keys.
* **Semantic Long-Term Memory (`src/tanvi/knowledge/memory.py`):**
  * Local `sqlite-vec` + `FastEmbed` (`BAAI/bge-small-en-v1.5`) vector storage with automatic contradiction replacement and `forget_memory` support.

---

## Privacy & Data Flow (Honest Disclosure)

By default, T.A.N.V.I. uses a hybrid cloud + local architecture for speed on CPU-only laptops:
* **Speech-to-Text (`src/tanvi/voice/stt.py`):** Captured mic audio is sent to **Groq Whisper** unless offline/missing key, in which case local `faster-whisper` runs on-device.
* **Reasoning & Screen Vision (`src/tanvi/agent/llm.py`, `src/tanvi/perception/vision.py`):** Prompts, retrieved memory snippets, extracted file text, and explicit screen captures are sent to **Google Gemini** when `llm.provider: "gemini"` (or kept 100% local when set to `llm.provider: "ollama"`). Screen capture is triggered only on explicit screen queries or `capture_screen`.
* **Text-to-Speech (`src/tanvi/voice/tts.py`):** Spoken replies are synthesized by **Microsoft Edge-TTS** (or optional Google Cloud TTS).
* **Local Persistence (`data/`):** Vector memories (`data/memory.db`), rotating diagnostics (`data/logs/tanvi.log`), and conversation logs (`data/chat_history.jsonl`) are stored locally. Conversation logging and retention days are configurable in `settings.yaml` under `privacy.persist_chat_history` and `privacy.chat_history_retention_days`.

---

## Project Layout

All source lives in one package, `src/tanvi/` (imported as `tanvi`). Dependencies only point downward: `agent → safety → actions`, with `voice`, `perception`, `knowledge`, `ui` and `utils` as leaf services.

```text
main.py                     Entry point (puts src/ on sys.path, starts the orchestrator)
config/                     settings.example.yaml (settings.yaml is git-ignored)
src/tanvi/
  paths.py                  PROJECT_ROOT / DATA_DIR / CONFIG_DIR — the only path anchor
  agent/
    orchestrator.py         Wires components; closed-loop turn engine; voice loop
    llm.py                  Gemini + Ollama client, native tool calling
    permissions.py          Classifies spoken yes/no replies to pending permissions
    prompts.py              Observation prompts fed back to the LLM
    speech_stream.py        Linear-time streaming sentence splitter for TTS
    tool_calls.py           Parses native tool calls + legacy XML tags into ParsedReply
  safety/
    policy.py               Safety rules as data (protected paths, dangerous apps/keys/extensions)
    judge.py                Fail-closed SafetyJudge, taint gate, dry-run
  actions/
    registry.py             @action decorator + ActionRegistry (single source of truth)
    controller.py           DesktopController composed from the domain mixins below
    apps.py files.py input_ctrl.py messaging.py system.py documents.py common.py
  voice/                    stt.py tts.py hotkey.py wake_word.py audio.py
  perception/               vision.py local_vision.py uia.py
  knowledge/                memory.py internet.py
  ui/                       hud.py
  utils/                    config.py logger.py
tests/                      pytest suites (`-m "not live"` runs offline in CI)
```

The package sits under `src/` on purpose. The desktop tools treat a spoken `Tanvi/…` prefix as "the T.A.N.V.I. project folder", so on-disk source paths must never start with `tanvi/`.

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
The terminal shows the live conversation (`You: ...` / `TANVI: ...`). It is never written to `data/logs/tanvi.log`, which only stores redacted lengths.

- Hide the terminal transcript (e.g. while screen sharing): `$env:TANVI_HIDE_TRANSCRIPT = "1"; python main.py`
- Also write full conversation text into the log file for debugging: `$env:TANVI_DIAGNOSTIC_LOGGING = "1"; python main.py`

### 4. Run Tests
Offline unit & security regression tests (also run in GitHub Actions on `windows-latest`):
```powershell
python -m pytest -v
```
Plain `pytest` runs only these offline tests (`pytest.ini` adds `-m "not live"`).

Live desktop / Ollama / cloud integration tests move your real mouse and keyboard, so close anything private first:
```powershell
python -m pytest -m live -v
```
The live WhatsApp tests are skipped unless you name a chat you own. One of them really sends a message, so use your "Message yourself" chat:
```powershell
$env:TANVI_LIVE_WA_CONTACT = "Your Name (You)"; python -m pytest -m live -v
```

---

## License

Released under the [MIT License](LICENSE).
