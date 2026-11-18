# T.A.N.V.I. 🎙️⚡
### **Technological Autonomous Neural Virtual Intelligence**

> *A low-latency, voice-first personal AI assistant engineered for desktop productivity, real-time grounded research, and natural conversational interaction.*

```text
  _______    _      _   _  __      __  _____ 
 |__   __|  / \    | \ | | \ \    / / |_   _|
    | |    / _ \   |  \| |  \ \  / /    | |  
    | |   / ___ \  | . ` |   \ \/ /     | |  
    |_|  /_/   \_\ |_|\__|    \__/     |_|   

    Technological Autonomous Neural Virtual Intelligence
```

---

## 🌟 Overview

**T.A.N.V.I.** is a next-generation voice-first AI assistant running natively on your laptop. Unlike traditional voice assistants that suffer from annoying wake-word misfires, unnatural robotic voices, or outdated information, T.A.N.V.I. is architected around **human-first interaction principles**:

* 🎯 **Wispr Flow-Style Push-to-Talk (`Ctrl + Alt`):** Zero false triggers, zero awkward interruptions, and no premature cutoffs while you pause to think.
* 🧠 **Frontier Cloud Intelligence with Offline Fallback:** Powered by **Google Gemini 3.5 Flash Lite** for deep contextual reasoning, with automatic failover to local **Ollama (`qwen2.5:3b`)**.
* 🗣️ **Ultra-Realistic Human Voice:** High-fidelity neural speech synthesis via Edge-TTS (`en-US-AvaNeural` / `en-IN-NeerjaExpressiveNeural`) with threaded, gapless streaming audio playback.
* 🌐 **Zero-Misinformation Real-Time Search:** Multi-tier search architecture utilizing live Google News RSS feeds with exact publication timestamps and Tavily AI search mode.
* 👁️ **Multimodal Screen Vision ("Look at my Screen"):** Native desktop capture (`modules/vision.py`) streaming high-resolution visual context directly to Gemini 3.5 Flash Lite to diagnose errors, inspect code, and explain diagrams.
* 💾 **Long-Term Vector Memory (RAG):** Local semantic vector database powered by `sqlite-vec` and `fastembed` that remembers your preferences and personal facts across sessions.

---

## 🏗️ Architecture & Pipeline

```text
[User Holds Ctrl+Alt] ──> [Microphone Capture] ──> [Win32 Release Trigger]
                                                          │
                                                          ▼
                                              [Groq Whisper STT (~250ms)]
                                                          │
                                                          ▼
                                              [Gemini 3.5 Flash Lite]
                                               ├─ Context Injection
                                               ├─ Vector Memory RAG
                                               └─ Tool Calling (<SEARCH>, <MEMORY>)
                                                          │
                                ┌─────────────────────────┴─────────────────────────┐
                                ▼                                                   ▼
                    [Live Google News / Tavily]                             [Sentence Streaming]
                                │                                                   │
                                └─────────────────► [Re-prompt]                     ▼
                                                                           [Neural TTS (Ava/Neerja)]
                                                                                    │
                                                                                    ▼
                                                                           [Gapless Audio Playback]
```

---

## ✨ Key Features

### 1. Wispr Flow-Style Hold-to-Talk Activation
* **Instant Soft Audio Chimes:** High-frequency chirp (660Hz ➔ 880Hz) on press signals recording has begun; pleasant drop (880Hz ➔ 440Hz) signals completion.
* **Trailing Consonant Buffer:** Automatically appends 150ms of audio after key release to preserve word endings and consonants.
* **Hands-Free Wake Word Mode:** Retains optional acoustic wake word detection (`openWakeWord`) with custom trained `Hey TANVI` models.

### 2. High-IQ Reasoning & Real-Time Tool Execution
* **Streaming XML Tool Tags:** Automatically triggers `<SEARCH>query</SEARCH>` for live weather, scores, or breaking news, and `<MEMORY>fact</MEMORY>` for permanent user details.
* **Zero-Hallucination Grounding:** Injects verified timestamps, media publishers, and facts directly into the prompt context to prevent outdated or mixed information.

### 3. Gapless Neural Speech Synthesis
* Synthesizes audio sentences in parallel background threads while the language model is still thinking, reducing perceived voice latency to sub-second speeds.

---

## 📁 Repository Structure

```text
T.A.N.V.I/
├── config/
│   ├── settings.example.yaml     # Configuration template (keys, models, voice)
│   └── settings.yaml             # Local active settings (git-ignored)
├── core/
│   └── orchestrator.py           # Central event-driven state machine & worker loop
├── modules/
│   ├── hotkey.py                 # Win32 Push-to-Talk polling & chime synthesizer
│   ├── internet.py               # Google News RSS & Tavily AI search engine
│   ├── llm.py                    # Dual Gemini Cloud / Ollama client
│   ├── memory.py                 # SQLite-vec semantic memory manager
│   ├── stt.py                    # Groq Whisper audio recording & transcription
│   ├── tts.py                    # Edge-TTS & native Windows audio pipeline
│   ├── vision.py                 # Multimodal screen capture & visual intent engine
│   └── wake_word.py              # openWakeWord acoustic detection
├── utils/
│   ├── audio.py                  # Audio normalization and device utilities
│   └── logger.py                 # Colored terminal logger
├── models/
│   ├── hello_tanvi.onnx          # Wake word model (Hello Tanvi)
│   └── hey_tanvi.onnx            # Wake word model (Hey Tanvi)
├── main.py                       # Application entry point
├── requirements.txt              # Production Python dependencies
└── Project.md                    # Core project memory & development log
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
* **Operating System:** Windows 10/11 (64-bit)
* **Python:** Python 3.10 to 3.14
* **Hardware:** Minimum 8GB RAM (16GB recommended); runs 100% on CPU without requiring an external GPU.

### 2. Clone the Repository
```bash
git clone https://github.com/<YOUR_USERNAME>/TANVI.git
cd TANVI
```

### 3. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 4. Configuration
Copy the configuration template and create your local `settings.yaml`:
```bash
copy config\settings.example.yaml config\settings.yaml
```

Open `config/settings.yaml` and add your free API keys:
* **Groq API Key:** Get a free key at [console.groq.com](https://console.groq.com/keys)
* **Gemini API Key:** Get a free key at [aistudio.google.com](https://aistudio.google.com/)
* *(Optional)* **Tavily Search Key:** Get 1,000 free searches/month at [tavily.com](https://tavily.com/)

*(All three APIs offer permanent free tiers with zero credit cards, zero prepayments, and zero billing requirements).*

### 5. Launch TANVI
```bash
python main.py
```

---

## 🎮 How to Interact

1. **Speak to TANVI:** Press and hold `Ctrl + Alt`. You will hear a soft beep.
2. **Talk Naturally:** Speak your prompt or question. You can pause or breathe freely while holding the keys.
3. **Send:** Release `Ctrl + Alt`. You will hear a confirmation beep, and TANVI will transcribe, research, and respond aloud.

---

## 🛡️ Privacy & Local Security

* **Zero Local Credential Leaks:** All API keys and session memory databases are excluded from Git version control via `.gitignore`.
* **Zero Unnecessary Cloud Cost:** Runs on free-tier APIs and local processing to maintain a strict ₹0 ($0) operational budget.

---

## 📜 License
MIT License. Open-source and free for personal and educational use.
