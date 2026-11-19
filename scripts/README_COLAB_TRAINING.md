# T.A.N.V.I. — Google Colab GUI Vision-Action Training Guide

This guide walks you through training your own **Local Vision-Action Grounding Model** (`tanvi-gui`) on **Google Colab (100% Free T4 GPU)** and exporting it directly into **Ollama** on your laptop.

---

## 🚀 Why Train a Specialized GUI Vision Model?

| Capability | General Models (e.g. standard Qwen / LLaVA) | Trained TANVI Vision-Action (`tanvi-gui`) |
| :--- | :--- | :--- |
| **Output Format** | Conversational paragraphs | Exact normalized screen coordinates `[x, y]` |
| **GUI Grounding** | Guesses or hallucinates coordinates | Pinpoints exact buttons, search bars, links, & contacts |
| **Speed & VRAM** | Heavy, slow | 2 Billion parameters (runs smoothly on CPU/iGPU via Ollama) |
| **Latency** | Cloud roundtrips (5-8s) | Local instant inference (< 1.5s) |

---

## 🛠️ Step-by-Step Training Instructions

### Step 1: Open Google Colab
1. Go to [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload `scripts/TANVI_GUI_Vision_Action_Model_Colab.ipynb` from this project.
3. In Colab, click **Runtime** > **Change runtime type** > Select **T4 GPU** (Free) > Click **Save**.

### Step 2: Run the Notebook
Click **Runtime** > **Run all** (or run each cell sequentially with `Shift + Enter`).

The notebook will:
1. Install dependencies (`unsloth`, `peft`, `bitsandbytes`, `transformers`, `llama.cpp`).
2. Load the base vision-language model (`Qwen/Qwen2-VL-2B-Instruct` or `vikhyatk/moondream2`).
3. Prepare the GUI grounding dataset (Windows UI elements, WhatsApp controls, search bars, browser tabs, ScreenSpot).
4. Fine-tune using 4-bit QLoRA in ~25 minutes.
5. Export the merged model directly to quantized GGUF format (`tanvi-gui-2b-q4_k_m.gguf`).
6. Generate the Ollama `Modelfile`.
7. Download the GGUF file directly to your laptop (or save it to your Google Drive).

---

## 💻 Step 3: Load into Ollama on Your Windows PC

Once the `tanvi-gui-2b-q4_k_m.gguf` file is downloaded onto your laptop:

1. Move `tanvi-gui-2b-q4_k_m.gguf` and the generated `Modelfile` to `C:\Users\Chaitanya Joshi\Documents\T.A.N.V.I\models\`.
2. Open PowerShell in the project directory:
   ```powershell
   ollama create tanvi-gui -f models/Modelfile
   ```
3. Verify that the model is loaded:
   ```powershell
   ollama list
   ```
   You will see `tanvi-gui:latest` ready in your local library!

---

## 🎯 How TANVI Uses the Model Automatically

In `config/settings.yaml`, update the vision model setting:
```yaml
local_vision:
  enabled: true
  model: "tanvi-gui"   # or "moondream"
  host: "http://localhost:11434"
```

When you speak to TANVI (e.g. *"Click on Parth's chat"*, *"Open the search bar"*, *"Tap the video call icon"*):
1. TANVI captures your screen.
2. The local vision model extracts the exact coordinates `[x, y]`.
3. TANVI performs the action with **Focus Shield** (restoring your mouse and active window immediately so you continue working uninterrupted!).
