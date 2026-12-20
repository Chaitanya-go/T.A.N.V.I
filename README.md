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
* **Background Task Engine (`src/tanvi/tasks/`):** one spoken goal becomes a planned, approved and verified multi-step task.
  * The assistant hands multi-step goals to `start_task`. A planner model then works through general tools until `finish_task`: `find_files`, `scan_documents`, `classify_documents`, `extract_information`, `compute`, `move_files`, `copy_files`, `rename_files`, `undo_operation`, `ask_user`, plus every desktop action through ActionGate.
  * Nothing is task-specific: the planner derives classification criteria and extraction fields from the user's words (resumes, papers on a topic, receipts and totals, exam deadlines…).
  * **It understands the task before acting:** a required task brief records the goal, what "done" means, the forms the target takes, the scope, the success checks and the strategy. A metadata-only survey then skips datasets, code projects, model folders and programs (each with a reason), keeps photo libraries for last and ranks the remaining candidates. Time estimates are based on the actual workload.
  * **It loops until the goal is met:** when the planner says it's done, a separate goal check compares the success checks against the evidence. If anything is unmet (for example candidates never examined), the planner is sent back with exactly what's missing, for up to 3 rounds. A result that is never confirmed is reported as partial, never as done.
  * **Every file accounted for:** each eligible document ends as read, empty, unreadable (with the reason) or skipped (with the reason). A summary that claims "all" while coverage was incomplete is rejected.
  * **Task-scoped approvals:** one approval to read a folder for this task; one approval for the exact list of files to move or rename. Files are identity-checked, never overwritten, verified on disk, journaled and undoable.
  * **Keeps working while you talk:** ask "how much is done?", say pause / continue / cancel, "also include Documents", "what did you find?" or "undo".
  * **Safety inside tasks:**
    * Replies are read against what was actually asked. "Yes, keep them local" never sends anything, and "yes, copy them" never approves a move.
    * Dry-run and the Double-Esc panic switch reach background tasks, and every change is re-checked right before it runs.
    * Approving one file grants only that file version.
    * Undo compares a SHA-256 fingerprint, so a changed file is never touched.
    * The operation journal is written before anything changes, and interrupted operations are recovered at startup.
    * A summary that claims work the journal doesn't show is rejected. Uncertain or changed files are never moved from a set.
    * Totals separate verified, uncertain and missing values.
    * In Local Only mode, or after you decline Gemini, the planner never sees document text or values. `filter_set`, `compute` and `tell_user` answer you locally instead.
  * Measure it with `python scripts/task_benchmark.py --mode local|hybrid|gemini|signals`, which uses a synthetic 90-document corpus with ground truth.

---

## Privacy & Data Flow (Honest Disclosure)

By default, T.A.N.V.I. uses a hybrid cloud + local architecture for speed on CPU-only laptops:
* **Speech-to-Text (`src/tanvi/voice/stt.py`):** Captured mic audio is sent to **Groq Whisper** unless offline/missing key, in which case local `faster-whisper` runs on-device.
* **Reasoning & Screen Vision (`src/tanvi/agent/llm.py`, `src/tanvi/perception/vision.py`):** Prompts, retrieved memory snippets, extracted file text, and explicit screen captures are sent to **Google Gemini** when `llm.provider: "gemini"` (or kept 100% local when set to `llm.provider: "ollama"`). Screen capture is triggered only on explicit screen queries or `capture_screen`.
* **Text-to-Speech (`src/tanvi/voice/tts.py`):** Spoken replies are synthesized by **Microsoft Edge-TTS** (or optional Google Cloud TTS).
* **Tasks over your documents (`src/tanvi/tasks/`):** Reading and OCR always run on this computer. Extracted text and decisions are cached in `data/tasks/`. How documents are judged depends on `tasks.document_judge`:
  * `local` (Local Only): the local Ollama model and keyword signals. No document text leaves the computer.
  * `hybrid` (default): local first. Only documents the local side is unsure about can go to Gemini, and only after TANVI asks you and you say yes (once per task). It sends short excerpts: the opening plus the lines carrying evidence, with emails, phone numbers, ID/PAN/Aadhaar/card/account numbers, UPI IDs and links removed. File names are not sent.
  * `gemini`: Gemini judges every candidate, still with consent and the same minimal, redacted excerpts.

  Under every mode:
  * Documents that look sensitive (ID cards, bank or card details, passwords, medical, salary or tax records) never go to Gemini unless `tasks.cloud_allow_sensitive: true`.
  * The task planner (a cloud model when `llm.provider` is `gemini`) gets file names, counts and redacted reasons. It never gets sensitive documents' contents or values; totals are computed locally.
  * If a model is offline, TANVI keeps going and marks the affected documents "needs review" instead of guessing.

  **What TANVI remembers between tasks** (`tasks.memory`, on by default, stored only in `data/tasks/`):
  * Files are recognised by a fingerprint of their content (SHA-256). A moved, renamed or copied document is not read or judged again, and a changed one always is.
  * Your corrections ("the template isn't a certificate", "the workshop one counts too") are remembered for later tasks. TANVI records one only when it quotes words you actually said during the task, and it tells you aloud what it will remember. Documents you approved filing as a confirmed match are remembered too; uncertain ones are not.
  * Repeating a task shows what is new or changed in a folder since TANVI last looked, so already-read files cost nothing.
  * Outdated knowledge lapses: a file's facts stop applying when its content changes. Once a day, TANVI drops cached text (older than 30 days) of files that no longer exist, model verdicts older than six months and approvals older than a year. Your own corrections stay until you say "forget what you learned about certificates" (or "forget everything").
  * Memory holds fingerprints, labels, file locations and your words, never document text, and none of it is sent anywhere.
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
  tasks/                    Background task engine: engine.py manager.py tools.py state.py (loop, routing, tools)
                            scanner.py extract.py doc_index.py scope.py (read every document, account for each)
                            analyst.py (criteria-driven classify / extract; local / hybrid / gemini modes; cache)
                            privacy.py (sensitivity detection, redaction, minimal excerpts) fileops.py (verified, undoable file ops)
                            benchmark.py (synthetic corpus + scoring; scripts/task_benchmark.py runs it)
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
