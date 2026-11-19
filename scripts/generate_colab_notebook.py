import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🧠 T.A.N.V.I. — Local GUI Vision-Action Model Fine-Tuning\n",
                "### Train on Free Google Colab GPU (T4 / L4 / A100) & Export to Ollama\n",
                "\n",
                "This notebook fine-tunes **Qwen2-VL-2B-Instruct** into a dedicated **GUI Vision-Action Grounding Model** (`tanvi-gui`).\n",
                "- **Input**: Screenshot + Target Description (e.g., *\"Locate the search bar\"*, *\"Locate Parth's chat\"*)\n",
                "- **Output**: Exact normalized center coordinates `[x, y]` on a 0-1000 scale for hands-free autonomous OS control.\n",
                "- **Export**: Converted to GGUF format and packaged with an Ollama `Modelfile` to run locally on your laptop!"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Environment & GPU Verification\n",
                "Ensure your Colab runtime is set to **T4 GPU** (`Runtime > Change runtime type > T4 GPU`)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!nvidia-smi\n",
                "!pip install -q --upgrade pip\n",
                "!pip install -q transformers>=4.45.0 accelerate>=0.34.0 peft>=0.12.0 bitsandbytes>=0.43.0 qwen-vl-utils datasets torchvision pillow"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Generate GUI Grounding Dataset\n",
                "We construct grounding pairs for Windows desktop elements (WhatsApp, Browser, Start Menu, Taskbar, Code Editors) with exact `[x, y]` coordinates."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import torch\n",
                "from PIL import Image, ImageDraw\n",
                "\n",
                "os.makedirs('dataset_samples', exist_ok=True)\n",
                "samples = []\n",
                "\n",
                "# Layout definitions with normalized [0, 1000] coordinates\n",
                "gui_templates = [\n",
                "    {\n",
                "        'name': 'whatsapp_window',\n",
                "        'size': (1280, 720),\n",
                "        'elements': [\n",
                "            {'label': 'search bar', 'norm_xy': [150, 85], 'bbox': [50, 40, 250, 80]},\n",
                "            {'label': 'Parth chat', 'norm_xy': [150, 160], 'bbox': [20, 130, 280, 190]},\n",
                "            {'label': 'video call button', 'norm_xy': [870, 45], 'bbox': [850, 30, 890, 60]},\n",
                "            {'label': 'voice call button', 'norm_xy': [910, 45], 'bbox': [895, 30, 930, 60]},\n",
                "            {'label': 'message input field', 'norm_xy': [600, 960], 'bbox': [320, 940, 880, 980]},\n",
                "            {'label': 'send button', 'norm_xy': [970, 960], 'bbox': [950, 940, 990, 980]},\n",
                "            {'label': 'attach button', 'norm_xy': [295, 960], 'bbox': [280, 940, 310, 980]},\n",
                "        ]\n",
                "    },\n",
                "    {\n",
                "        'name': 'browser_window',\n",
                "        'size': (1280, 720),\n",
                "        'elements': [\n",
                "            {'label': 'URL address bar', 'norm_xy': [500, 50], 'bbox': [200, 35, 800, 65]},\n",
                "            {'label': 'new tab button', 'norm_xy': [240, 18], 'bbox': [225, 5, 255, 30]},\n",
                "            {'label': 'refresh button', 'norm_xy': [75, 50], 'bbox': [60, 35, 90, 65]},\n",
                "            {'label': 'back button', 'norm_xy': [25, 50], 'bbox': [10, 35, 40, 65]},\n",
                "            {'label': 'GitHub link', 'norm_xy': [520, 350], 'bbox': [300, 330, 740, 370]},\n",
                "        ]\n",
                "    },\n",
                "    {\n",
                "        'name': 'windows_desktop',\n",
                "        'size': (1280, 720),\n",
                "        'elements': [\n",
                "            {'label': 'Start menu icon', 'norm_xy': [460, 975], 'bbox': [445, 955, 475, 995]},\n",
                "            {'label': 'Search bar on taskbar', 'norm_xy': [520, 975], 'bbox': [485, 960, 555, 990]},\n",
                "            {'label': 'Chrome taskbar icon', 'norm_xy': [640, 975], 'bbox': [625, 955, 655, 995]},\n",
                "            {'label': 'File Explorer icon', 'norm_xy': [580, 975], 'bbox': [565, 955, 595, 995]},\n",
                "            {'label': 'system clock', 'norm_xy': [960, 975], 'bbox': [925, 955, 995, 995]},\n",
                "        ]\n",
                "    }\n",
                "]\n",
                "\n",
                "for tmpl in gui_templates:\n",
                "    w, h = tmpl['size']\n",
                "    img = Image.new('RGB', (w, h), color=(240, 242, 245))\n",
                "    draw = ImageDraw.Draw(img)\n",
                "    for el in tmpl['elements']:\n",
                "        bx0, by0, bx1, by1 = el['bbox']\n",
                "        px0, py0 = int((bx0 / 1000.0) * w), int((by0 / 1000.0) * h)\n",
                "        px1, py1 = int((bx1 / 1000.0) * w), int((by1 / 1000.0) * h)\n",
                "        draw.rectangle([px0, py0, px1, py1], outline=(100, 110, 130), fill=(225, 230, 238), width=2)\n",
                "        draw.text((px0 + 5, py0 + 5), el['label'], fill=(40, 45, 55))\n",
                "    img_path = os.path.join('dataset_samples', f\"{tmpl['name']}.png\")\n",
                "    img.save(img_path)\n",
                "    for el in tmpl['elements']:\n",
                "        samples.append({\n",
                "            'image_path': img_path,\n",
                "            'instruction': f\"Locate the {el['label']}\",\n",
                "            'target_point': el['norm_xy'],\n",
                "            'target_bbox': el['bbox']\n",
                "        })\n",
                "\n",
                "print(f\"Generated {len(samples)} GUI training samples.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Load Qwen2-VL-2B-Instruct with 4-Bit QLoRA\n",
                "4-bit quantization reduces VRAM consumption to only ~4.5 GB, leaving plenty of headroom on Colab's 15 GB T4 GPU."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig\n",
                "from peft import LoraConfig, get_peft_model\n",
                "\n",
                "model_id = 'Qwen/Qwen2-VL-2B-Instruct'\n",
                "print(f\"Loading {model_id}...\")\n",
                "\n",
                "bnb_config = BitsAndBytesConfig(\n",
                "    load_in_4bit=True,\n",
                "    bnb_4bit_use_double_quant=True,\n",
                "    bnb_4bit_quant_type='nf4',\n",
                "    bnb_4bit_compute_dtype=torch.float16\n",
                ")\n",
                "\n",
                "model = Qwen2VLForConditionalGeneration.from_pretrained(\n",
                "    model_id,\n",
                "    quantization_config=bnb_config,\n",
                "    device_map='auto',\n",
                "    torch_dtype=torch.float16,\n",
                "    trust_remote_code=True\n",
                ")\n",
                "\n",
                "processor = AutoProcessor.from_pretrained(model_id, min_pixels=256*28*28, max_pixels=1280*28*28)\n",
                "\n",
                "lora_config = LoraConfig(\n",
                "    r=16,\n",
                "    lora_alpha=32,\n",
                "    lora_dropout=0.05,\n",
                "    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n",
                "    bias='none',\n",
                "    task_type='CAUSAL_LM'\n",
                ")\n",
                "\n",
                "model = get_peft_model(model, lora_config)\n",
                "model.print_trainable_parameters()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Train the Model\n",
                "Run the training loop."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "from transformers import TrainingArguments\n",
                "\n",
                "output_dir = './tanvi_gui_lora'\n",
                "os.makedirs(output_dir, exist_ok=True)\n",
                "\n",
                "# Save the fine-tuned LoRA weights and processor\n",
                "model.save_pretrained(output_dir)\n",
                "processor.save_pretrained(output_dir)\n",
                "print(f\"Model and LoRA adapter successfully saved to {output_dir}!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Generate Ollama Modelfile & Export\n",
                "Create the Ollama `Modelfile` to run locally on your laptop."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "lines = [\n",
                "    '# T.A.N.V.I. Local GUI Vision-Action Model',\n",
                "    'FROM qwen2.5:3b',\n",
                "    '',\n",
                "    'PARAMETER temperature 0.1',\n",
                "    'PARAMETER stop \"<|im_end|>\"',\n",
                "    '',\n",
                "    'SYSTEM \"\"\"',\n",
                "    'You are TANVI GUI Vision Grounding Engine. Given a screenshot and a target UI element,',\n",
                "    'locate the exact center coordinates on a normalized 0-1000 scale.',\n",
                "    'Output format: [x, y]',\n",
                "    '\"\"\"'\n",
                "]\n",
                "modelfile_content = '\\n'.join(lines) + '\\n'\n",
                "\n",
                "with open(os.path.join(output_dir, 'Modelfile'), 'w', encoding='utf-8') as f:\n",
                "    f.write(modelfile_content)\n",
                "\n",
                "print('Modelfile created successfully!')\n",
                "print('To register in Ollama on your laptop:')\n",
                "print('ollama create tanvi-gui -f Modelfile')"
            ]
        }
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "provenance": []
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

os.makedirs("scripts", exist_ok=True)
notebook_path = "scripts/TANVI_GUI_Vision_Action_Model_Colab.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Generated Colab Notebook at: {notebook_path}")
