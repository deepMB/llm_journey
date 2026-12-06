import json
from pathlib import Path

def get_day4_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# ⚡ Day 4: Quantization & QLoRA - Fine-Tuning on 4GB VRAM\n",
            "\n",
            "Welcome to **Day 4**!\n",
            "\n",
            "In Day 3, we learned how LoRA slashes optimizer memory. But what if the **model weights alone** are too large for our 4GB RTX 3050?\n",
            "- A 1.1B model in FP16 takes ~2.2 GB VRAM.\n",
            "- A 3B model in FP16 takes ~6.0 GB VRAM (OOM on 4GB!).\n",
            "\n",
            "Enter **QLoRA (Quantized Low-Rank Adaptation - Dettmers et al., 2023)**.\n",
            "QLoRA quantizes the frozen base model down to **4-bit NormalFloat (NF4)**, cutting weight memory by **75%**, while keeping LoRA adapters in 16-bit precision for zero loss in accuracy!\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Understand precision formats: **FP32 vs FP16 vs INT8 vs NF4**.\n",
            "2. Understand the 3 innovations of QLoRA: **NF4 (NormalFloat4)**, **Double Quantization**, and **Paged Optimizers**.\n",
            "3. Master the 3 pillars of 4GB VRAM training: **k-bit quantization**, **gradient checkpointing**, and **gradient accumulation**.\n",
            "4. Configure `BitsAndBytesConfig` in Hugging Face `transformers`.\n",
            "5. Prepare models with `peft.prepare_model_for_kbit_training`.\n",
            "6. Hands-on: Quantize a model and measure its VRAM footprint."
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. What is Quantization?\n",
            "\n",
            "Computers represent numbers using bits:\n",
            "| Format | Bits | Bytes / Parameter | Description |\n",
            "|---|---|---|---|\n",
            "| **FP32** | 32 bits | 4 bytes | Standard single precision (1 sign, 8 exponent, 23 mantissa) |\n",
            "| **FP16** | 16 bits | 2 bytes | Half precision (1 sign, 5 exponent, 10 mantissa) |\n",
            "| **BF16** | 16 bits | 2 bytes | Brain Float (1 sign, 8 exponent, 7 mantissa - wider dynamic range) |\n",
            "| **INT8** | 8 bits | 1 byte | Integer representation with scale and zero-point |\n",
            "| **FP4 / NF4** | 4 bits | 0.5 bytes | 4-bit representation (stores two weights per byte!) |\n",
            "\n",
            "### The 3 Core Innovations of QLoRA:\n",
            "1. **NF4 (NormalFloat4)**: Pre-trained neural network weights are not uniformly distributed; they follow a zero-mean normal distribution $\\mathcal{N}(0, \\sigma^2)$. NF4 builds quant bins with equal probability mass under a Gaussian, minimizing information loss.\n",
            "2. **Double Quantization (DQ)**: Quantization requires storing scaling constants $c$. Double quantization quantizes the quantization constants themselves, saving ~0.37 bits per parameter.\n",
            "3. **Paged Optimizers**: Uses CUDA Unified Memory to automatically page optimizer memory to CPU RAM if an unexpected activation spike occurs, preventing catastrophic CUDA OOM."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: BitsAndBytesConfig in Hugging Face\n",
            "import torch\n",
            "from transformers import BitsAndBytesConfig\n",
            "\n",
            "# Define the gold-standard 4-bit QLoRA configuration\n",
            "bnb_config = BitsAndBytesConfig(\n",
            "    load_in_4bit=True,\n",
            "    bnb_4bit_quant_type=\"nf4\",            # NormalFloat4\n",
            "    bnb_4bit_use_double_quant=True,       # Nested/Double Quantization\n",
            "    bnb_4bit_compute_dtype=torch.float16  # Compute in FP16 during forward/backward pass\n",
            ")\n",
            "\n",
            "print(\"BitsAndBytesConfig created successfully:\")\n",
            "for k, v in bnb_config.to_dict().items():\n",
            "    if \"4bit\" in k:\n",
            "        print(f\"  {k:28}: {v}\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. The 3 Pillars of 4GB VRAM Training\n",
            "\n",
            "To never see `RuntimeError: CUDA out of memory` on your RTX 3050 4GB GPU, always apply these three techniques simultaneously:\n",
            "\n",
            "### Pillar 1: Gradient Checkpointing (Activation Memory Saver)\n",
            "- **The Problem**: During the forward pass, PyTorch stores all intermediate activation tensors at every layer so it can compute gradients during the backward pass. For long sequences, activations use **more VRAM than the model itself**!\n",
            "- **The Solution**: `gradient_checkpointing_enable()`. Instead of storing activations, PyTorch discards them and simply recomputes them on-the-fly during the backward pass.\n",
            "- **Trade-off**: Saves ~70% activation memory at the cost of ~20-30% slower training.\n",
            "\n",
            "### Pillar 2: Gradient Accumulation (Virtual Batch Size)\n",
            "- In 4GB VRAM, `per_device_train_batch_size = 1` or `2`.\n",
            "- A batch size of 1 can be noisy and unstable for gradient descent.\n",
            "- With `gradient_accumulation_steps = 8`, PyTorch performs 8 forward and backward passes, accumulating the gradients without updating weights. On step 8, `optimizer.step()` is called!\n",
            "- **Result**: Effective batch size = $1 \\times 8 = 8$, using only the VRAM of batch size 1!\n",
            "\n",
            "### Pillar 3: k-Bit Model Preparation\n",
            "- `prepare_model_for_kbit_training()` freezes 4-bit weights and casts LayerNorm layers to FP32 to prevent numerical underflow/overflow."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 2: Loading a Model with QLoRA & Fallback Handling\n",
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n",
            "from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, TaskType\n",
            "\n",
            "model_id = \"HuggingFaceTB/SmolLM2-135M-Instruct\"\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_id)\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "\n",
            "cuda_available = torch.cuda.is_available()\n",
            "print(f\"CUDA Available: {cuda_available}\")\n",
            "\n",
            "if cuda_available:\n",
            "    try:\n",
            "        print(\"Loading 4-bit quantized model onto GPU...\")\n",
            "        model = AutoModelForCausalLM.from_pretrained(\n",
            "            model_id,\n",
            "            quantization_config=bnb_config,\n",
            "            device_map=\"auto\"\n",
            "        )\n",
            "        # Prepare for k-bit training\n",
            "        model = prepare_model_for_kbit_training(model)\n",
            "        print(\"Successfully loaded in 4-bit NF4!\")\n",
            "    except Exception as e:\n",
            "        print(f\"Note on bitsandbytes: {e}\")\n",
            "        print(\"Falling back to standard FP16 loading...\")\n",
            "        model = AutoModelForCausalLM.from_pretrained(\n",
            "            model_id,\n",
            "            torch_dtype=torch.float16,\n",
            "            device_map=\"auto\"\n",
            "        )\n",
            "else:\n",
            "    print(\"Running in CPU mode for architecture inspection...\")\n",
            "    model = AutoModelForCausalLM.from_pretrained(\n",
            "        model_id,\n",
            "        torch_dtype=torch.float32,\n",
            "        low_cpu_mem_usage=True\n",
            "    )\n",
            "\n",
            "# Enable gradient checkpointing for activation memory savings\n",
            "if hasattr(model, \"gradient_checkpointing_enable\"):\n",
            "    model.gradient_checkpointing_enable()\n",
            "    print(\"Gradient Checkpointing Enabled.\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Attaching LoRA Adapters to Quantized Weights\n",
            "\n",
            "In QLoRA, the forward pass works like this:\n",
            "1. Input tensor $x$ arrives in **FP16**.\n",
            "2. Base weights are dequantized from **4-bit NF4 to FP16 on the fly** in GPU registers.\n",
            "3. Base output is computed: $W_0 x$.\n",
            "4. LoRA adapter output is computed: $\\frac{\\alpha}{r} B(Ax)$.\n",
            "5. Both outputs are added together: $y = W_0 x + \\frac{\\alpha}{r} B(Ax)$.\n",
            "\n",
            "**Key point**: The base weights are *never* stored in FP16 in VRAM. They only exist in FP16 inside the GPU's fast SRAM/registers during active multiplication, then are discarded!"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 3: Attach LoRA to Quantized Model\n",
            "peft_config = LoraConfig(\n",
            "    r=16,\n",
            "    lora_alpha=32,\n",
            "    target_modules=[\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"],\n",
            "    lora_dropout=0.05,\n",
            "    bias=\"none\",\n",
            "    task_type=TaskType.CAUSAL_LM\n",
            ")\n",
            "\n",
            "qlora_model = get_peft_model(model, peft_config)\n",
            "qlora_model.print_trainable_parameters()\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. The 4GB VRAM Training Arguments Blueprint\n",
            "\n",
            "Here is the golden `TrainingArguments` template for any 4GB GPU:"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "from transformers import TrainingArguments\n",
            "\n",
            "training_args_4gb_preset = TrainingArguments(\n",
            "    output_dir=\"./qlora_output\",\n",
            "    \n",
            "    # 1. Micro-batch size to keep activation memory minimal\n",
            "    per_device_train_batch_size=1,\n",
            "    \n",
            "    # 2. Gradient accumulation to achieve effective batch size of 8\n",
            "    gradient_accumulation_steps=8,\n",
            "    \n",
            "    # 3. Learning rate for LoRA (typically 1e-4 to 3e-4)\n",
            "    learning_rate=2e-4,\n",
            "    \n",
            "    # 4. Learning rate schedule\n",
            "    lr_scheduler_type=\"cosine\",\n",
            "    warmup_ratio=0.05,\n",
            "    \n",
            "    # 5. Enable mixed precision\n",
            "    fp16=torch.cuda.is_available(),\n",
            "    \n",
            "    # 6. Enable gradient checkpointing\n",
            "    gradient_checkpointing=True,\n",
            "    \n",
            "    # 7. Optimizer: Paged AdamW 8-bit prevents activation spikes from crashing CUDA\n",
            "    optim=\"paged_adamw_8bit\" if torch.cuda.is_available() else \"adamw_torch\",\n",
            "    \n",
            "    # 8. Checkpoint housekeeping to protect 8GB System RAM and SSD\n",
            "    save_strategy=\"steps\",\n",
            "    save_steps=50,\n",
            "    save_total_limit=2,\n",
            "    logging_steps=10,\n",
            "    report_to=\"none\"\n",
            ")\n",
            "\n",
            "print(\"4GB VRAM Preset initialized successfully!\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Self-Check Quiz\n",
            "\n",
            "1. **Why does NF4 outperform standard INT4 for neural networks?**\n",
            "   - *Answer*: Because model weights follow a Gaussian distribution. NF4 bins are constructed based on normal distribution quantiles, ensuring each bin contains an equal probability of weights, which dramatically reduces quantization error.\n",
            "2. **What does Gradient Checkpointing trade off?**\n",
            "   - *Answer*: It trades compute time (~20-30% slower) for memory (slashes activation memory by 60-80% by recomputing forward activations during backprop rather than storing them).\n",
            "3. **What is the effective batch size if `per_device_train_batch_size = 2` and `gradient_accumulation_steps = 4`?**\n",
            "   - *Answer*: $2 \\times 4 = 8$.\n",
            "\n",
            "### 🛠️ Up Next\n",
            "Tomorrow in **Day 5**, we use the high-level **TRL (`SFTTrainer`)** library to put everything together into a complete, professional Supervised Fine-Tuning pipeline with loss curves and validation!"
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day4_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_04_quantization_and_qlora_4gb_vram.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
