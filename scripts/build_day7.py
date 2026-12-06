import json
from pathlib import Path

def get_day7_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🏆 Day 7: Evaluation, Model Merging & GGUF / Ollama Local Deployment\n",
            "\n",
            "Congratulations on reaching **Day 7** of your LLM Fine-Tuning Roadmap! 🎉\n",
            "\n",
            "You have trained models with LoRA, understood quantization, run full SFT with TRL, and aligned behavior with DPO. Today, we complete the lifecycle:\n",
            "1. **Evaluate** your fine-tuned model rigorously.\n",
            "2. **Merge** your LoRA adapter back into the base model weights.\n",
            "3. **Export to GGUF format** for zero-latency, high-speed local inference in **Ollama** and **LM Studio** on your **RTX 3050**.\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Master evaluation metrics: **Perplexity (PPL)**, Task-specific metrics (JSON parse accuracy), and **LLM-as-a-Judge**.\n",
            "2. Understand how `merge_and_unload()` mathematically folds $\\Delta W$ back into $W_0$.\n",
            "3. Learn the critical rule: Why merging must be done in FP16/BF16, not 4-bit.\n",
            "4. Understand the **GGUF format** and `llama.cpp` quantization tiers (Q4_K_M, Q5_K_M, Q8_0).\n",
            "5. Create an **Ollama Modelfile** and run interactive chat inference locally!"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. LLM Evaluation Framework\n",
            "\n",
            "How do we know if fine-tuning actually improved the model or just caused catastrophic forgetting?\n",
            "\n",
            "| Evaluation Type | Method | Best Used For |\n",
            "|---|---|---|\n",
            "| **Perplexity (PPL)** | $PPL = \\exp\\left(-\\frac{1}{T}\\sum_{t=1}^T \\log P(x_t \\mid x_{<t})\\right)$ | Measuring language modeling fluency and general domain adaptation |\n",
            "| **Deterministic Validation** | Exact Match, JSON Schema validation, Regex tests | Structured outputs, SQL generation, function calling |\n",
            "| **Standard Benchmarks** | MMLU, GSM8K, HumanEval, ARC | Broad reasoning and coding capabilities |\n",
            "| **LLM-as-a-Judge** | Pairwise comparison using Claude 3.5 / GPT-4 / Qwen-72B | Conversational quality, tone, nuance, helpfulness |\n",
            "\n",
            "Let's compute **Perplexity** on a test string:"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: Compute Perplexity (PPL)\n",
            "import math\n",
            "import torch\n",
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n",
            "\n",
            "model_id = \"HuggingFaceTB/SmolLM2-135M-Instruct\"\n",
            "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
            "\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_id)\n",
            "model = AutoModelForCausalLM.from_pretrained(\n",
            "    model_id,\n",
            "    torch_dtype=torch.float16 if device == \"cuda\" else torch.float32,\n",
            "    low_cpu_mem_usage=True\n",
            ").to(device)\n",
            "\n",
            "def calculate_perplexity(text, model, tokenizer):\n",
            "    encodings = tokenizer(text, return_tensors=\"pt\").to(device)\n",
            "    with torch.no_grad():\n",
            "        outputs = model(encodings.input_ids, labels=encodings.input_ids)\n",
            "        loss = outputs.loss.item()\n",
            "    return math.exp(loss)\n",
            "\n",
            "sample_domain_text = \"A neural network is trained using gradient descent to minimize cross-entropy loss.\"\n",
            "ppl = calculate_perplexity(sample_domain_text, model, tokenizer)\n",
            "print(f\"Domain sample: '{sample_domain_text}'\")\n",
            "print(f\"Base Model Perplexity: {ppl:.2f} (Lower is better)\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Merging LoRA Adapters into the Base Model\n",
            "\n",
            "During inference with a LoRA adapter:\n",
            "$$y = W_0 x + \\frac{\\alpha}{r} (B \\times A) x$$\n",
            "This requires two separate matrix multiplications at every forward pass, which adds **5-15% inference latency**.\n",
            "\n",
            "By **merging**, we compute:\n",
            "$$W_{\\text{final}} = W_0 + \\frac{\\alpha}{r} (B \\times A)$$\n",
            "And replace $W_0$ permanently with $W_{\\text{final}}$. \n",
            "The adapter disappears! The result is a standard, single standalone model with zero latency overhead.\n",
            "\n",
            "### ⚠️ Golden Rule for Merging\n",
            "**NEVER merge inside a 4-bit quantized model!**\n",
            "If you load a model with `load_in_4bit=True` and call `merge_and_unload()`, dequantization errors cause severe precision loss.\n",
            "\n",
            "**The Correct Merging Recipe:**\n",
            "1. Load base model in **FP16** (or BF16).\n",
            "2. Load PEFT adapter using `PeftModel.from_pretrained(base_model, adapter_dir)`.\n",
            "3. Call `merged_model = model.merge_and_unload()`.\n",
            "4. Save with `merged_model.save_pretrained(...)`."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 2: Merge LoRA Adapter back into Base Model\n",
            "from peft import PeftModel\n",
            "import os\n",
            "\n",
            "adapter_dir = \"./saved_adapter_day3\"\n",
            "merged_output_dir = \"./merged_model_smollm2\"\n",
            "\n",
            "if os.path.exists(adapter_dir):\n",
            "    print(f\"Found adapter at {adapter_dir}. Proceeding with merge...\")\n",
            "    # 1. Load clean base model in FP16\n",
            "    base_model = AutoModelForCausalLM.from_pretrained(\n",
            "        model_id,\n",
            "        torch_dtype=torch.float16 if device == \"cuda\" else torch.float32,\n",
            "        low_cpu_mem_usage=True\n",
            "    )\n",
            "    \n",
            "    # 2. Attach LoRA adapter\n",
            "    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)\n",
            "    \n",
            "    # 3. Mathematically merge Delta W into W0\n",
            "    merged_model = peft_model.merge_and_unload()\n",
            "    print(\"Successfully merged adapter weights into base weights!\")\n",
            "    \n",
            "    # 4. Save merged standalone model\n",
            "    merged_model.save_pretrained(merged_output_dir)\n",
            "    tokenizer.save_pretrained(merged_output_dir)\n",
            "    print(f\"Standalone merged model saved to: {merged_output_dir}\")\n",
            "else:\n",
            "    print(f\"Adapter at '{adapter_dir}' not found. Make sure Day 3 notebook was executed.\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Export to GGUF and Local Deployment (Ollama / LM Studio)\n",
            "\n",
            "Why is **GGUF** (GPT-Generated Unified Format) the king of local AI deployment?\n",
            "- **Zero VRAM Waste**: Packaged in a single compact binary file.\n",
            "- **Hybrid Offloading**: You can run an 8B model by offloading 20 layers to your 4GB RTX 3050 and the rest to your system RAM!\n",
            "- **Extreme Speed**: Powered by `llama.cpp` using SIMD CPU instructions and AVX2 / CUDA.\n",
            "\n",
            "### Standard Quantization Tiers:\n",
            "- **`Q4_K_M`**: 4-bit medium. Best overall speed/VRAM/quality trade-off for 4GB GPUs (recommended!).\n",
            "- **`Q5_K_M`**: 5-bit medium. Near-lossless precision with a slight memory increase.\n",
            "- **`Q8_0`**: 8-bit quantization. Virtually indistinguishable from FP16."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 3: Generating the Ollama Modelfile\n",
            "modelfile_content = \"\"\"# Modelfile for Fine-Tuned Model in Ollama\n",
            "FROM ./merged_model.gguf\n",
            "\n",
            "# Set chat template delimiters\n",
            "TEMPLATE \"\"\"{{ if .System }}<|im_start|>system\n",
            "{{ .System }}<|im_end|>\n",
            "{{ end }}{{ if .Prompt }}<|im_start|>user\n",
            "{{ .Prompt }}<|im_end|>\n",
            "{{ end }}<|im_start|>assistant\n",
            "\"\"\"\n",
            "\n",
            "# Runtime parameters\n",
            "PARAMETER stop \"<|im_end|>\"\n",
            "PARAMETER temperature 0.2\n",
            "PARAMETER top_p 0.9\n",
            "\"\"\"\n",
            "\n",
            "with open(\"Modelfile\", \"w\", encoding=\"utf-8\") as f:\n",
            "    f.write(modelfile_content.strip())\n",
            "\n",
            "print(\"Created 'Modelfile' for Ollama deployment!\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 🚀 Step-by-Step GGUF Conversion Guide with `llama.cpp`\n",
            "\n",
            "To convert any merged Hugging Face model to GGUF on Windows:\n",
            "\n",
            "```bash\n",
            "# 1. Clone llama.cpp repository\n",
            "git clone https://github.com/ggerganov/llama.cpp.git\n",
            "cd llama.cpp\n",
            "pip install -r requirements.txt\n",
            "\n",
            "# 2. Convert Hugging Face Safetensors to FP16 GGUF\n",
            "python convert_hf_to_gguf.py ../merged_model_smollm2/ --outfile smollm2_fp16.gguf\n",
            "\n",
            "# 3. Quantize to 4-bit (Q4_K_M)\n",
            "./llama-quantize smollm2_fp16.gguf smollm2_q4_k_m.gguf Q4_K_M\n",
            "\n",
            "# 4. Register with Ollama\n",
            "ollama create my-finetuned-model -f Modelfile\n",
            "\n",
            "# 5. Run lightning-fast local chat!\n",
            "ollama run my-finetuned-model\n",
            "```"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 4: Interactive Local Inference with the Merged Model\n",
            "if os.path.exists(merged_output_dir):\n",
            "    print(\"Testing direct inference on merged standalone model...\")\n",
            "    standalone_model = AutoModelForCausalLM.from_pretrained(\n",
            "        merged_output_dir,\n",
            "        torch_dtype=torch.float16 if device == \"cuda\" else torch.float32\n",
            "    ).to(device)\n",
            "    \n",
            "    prompt = \"<|im_start|>user\\nExplain the difference between SFT and DPO in one sentence.<|im_end|>\\n<|im_start|>assistant\\n\"\n",
            "    inputs = tokenizer(prompt, return_tensors=\"pt\").to(device)\n",
            "    \n",
            "    with torch.no_grad():\n",
            "        out = standalone_model.generate(**inputs, max_new_tokens=60, do_sample=False)\n",
            "    \n",
            "    generated = tokenizer.decode(out[0][inputs[\"input_ids\"].shape[1]:], skip_special_tokens=True)\n",
            "    print(\"\\nModel Response:\")\n",
            "    print(generated.strip())\n",
            "else:\n",
            "    print(\"Merged model directory not created yet.\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Graduation & The 7-Day Roadmap Summary\n",
            "\n",
            "You have journeyed through the full spectrum of modern LLM fine-tuning:\n",
            "\n",
            "```\n",
            "┌────────────────────────────────────────────────────────────────────────┐\n",
            "│                     YOUR 7-DAY MASTERY ACHIEVED                        │\n",
            "├──────────┬────────────────────────────┬────────────────────────────────┤\n",
            "│ Day 1    │ HF Stack & Tokenization    │ Memory Math & Causal Shifting  │\n",
            "│ Day 2    │ Dataset Engineering        │ ChatML & Prompt Loss Masking   │\n",
            "│ Day 3    │ PEFT & LoRA                │ Pure PyTorch Math & Adapter IO │\n",
            "│ Day 4    │ Quantization & QLoRA       │ NF4, Checkpointing, 4GB VRAM   │\n",
            "│ Day 5    │ Supervised Fine-Tuning     │ SFTTrainer & JSON Extraction   │\n",
            "│ Day 6    │ Preference Alignment       │ DPO without Reward Models      │\n",
            "│ Day 7    │ Evaluation & Deployment    │ Merging, GGUF & Ollama         │\n",
            "└──────────┴────────────────────────────┴────────────────────────────────┘\n",
            "```\n",
            "\n",
            "### 🎓 Where to Go From Here:\n",
            "1. **Scale up to 8B Models**: Apply the exact same QLoRA + gradient checkpointing configs on free Google Colab / Kaggle T4 GPUs to fine-tune `Llama-3.1-8B` or `Mistral-7B`.\n",
            "2. **Domain-Specific Projects**: Build fine-tuned agents for medical QA, legal clause extraction, code translation, or SQL synthesis.\n",
            "3. **Production Serving**: Deploy using **vLLM** for continuous batching or **Ollama** for edge and local desktop applications."
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day7_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_07_evaluation_merge_gguf_deployment.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
