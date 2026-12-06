import json
from pathlib import Path

def get_day1_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🚀 Day 1: Hugging Face Foundations, Causal LM Mechanics & Tokenization\n",
            "\n",
            "Welcome to **Day 1** of your 7-Day LLM Fine-Tuning Roadmap!\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Understand the modern **Hugging Face LLM Ecosystem** (`transformers`, `datasets`, `peft`, `trl`, `accelerate`).\n",
            "2. Master the **VRAM and RAM Mathematics** of LLMs (and how to train successfully on **4GB VRAM & 8GB RAM**).\n",
            "3. Deep dive into **Causal Language Model (Auto-regressive)** mechanics: token shifting, attention masks, and cross-entropy loss.\n",
            "4. Master **Tokenization**: Subwords (BPE), special tokens, padding sides, truncation, and data collation.\n",
            "5. Hands-on code: Load tokenizers, prepare inputs, inspect tensors, and compute memory budgets.\n",
            "\n",
            "---\n",
            "### ⚙️ Hardware Awareness (RTX 3050 4GB VRAM + 8GB System RAM)\n",
            "Throughout this course, all code is specifically designed to run on your laptop/desktop without triggering CUDA Out-Of-Memory (`CUDA: out of memory`) or System RAM crashes.\n",
            "\n",
            "| Component | Spec | Optimization Strategy |\n",
            "|---|---|---|\n",
            "| **GPU VRAM** | 4 GB | Use compact foundation models (135M - 500M - 1.1B), batch size = 1, gradient accumulation = 8, sequence length = 256-512 |\n",
            "| **System RAM** | 8 GB | Avoid loading whole datasets into memory; use memory-mapped Arrow tables and streaming |\n",
            "| **Precision** | FP16 / BF16 | Halves memory usage from standard FP32 with zero loss in generation quality |\n"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: Environment & Hardware Diagnostic\n",
            "import os\n",
            "import sys\n",
            "import psutil\n",
            "import torch\n",
            "\n",
            "print(f\"Python Version: {sys.version.split()[0]}\")\n",
            "print(f\"PyTorch Version: {torch.__version__}\")\n",
            "print(f\"CUDA Available: {torch.cuda.is_available()}\")\n",
            "\n",
            "if torch.cuda.is_available():\n",
            "    device_name = torch.cuda.get_device_name(0)\n",
            "    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n",
            "    print(f\"GPU: {device_name} ({vram_gb:.2f} GB VRAM)\")\n",
            "else:\n",
            "    print(\"Running on CPU (CUDA not detected in this Python environment).\")\n",
            "\n",
            "ram_gb = psutil.virtual_memory().total / (1024**3)\n",
            "ram_avail_gb = psutil.virtual_memory().available / (1024**3)\n",
            "print(f\"System RAM: {ram_gb:.2f} GB total ({ram_avail_gb:.2f} GB available)\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. The LLM Fine-Tuning Memory Equation\n",
            "\n",
            "Why does a 7-Billion parameter model crash immediately on a 4GB or even 12GB GPU during fine-tuning?\n",
            "\n",
            "Let's write down the mathematical memory budget during **Full Fine-Tuning** using the standard **AdamW** optimizer in 16-bit precision:\n",
            "\n",
            "$$\\text{Total Memory} = M_{\\text{weights}} + M_{\\text{gradients}} + M_{\\text{optimizer}} + M_{\\text{activations}} + M_{\\text{KV Cache}}$$\n",
            "\n",
            "For a model with $N$ billion parameters:\n",
            "1. **Model Weights (FP16)**: $2 \\times N$ bytes (e.g., 7B = 14 GB).\n",
            "2. **Gradients (FP16)**: $2 \\times N$ bytes (e.g., 7B = 14 GB).\n",
            "3. **AdamW Optimizer States (FP32)**: AdamW maintains 2 states per parameter: First moment ($m$) and Second moment ($v$). Each is stored in 32-bit float (4 bytes each) + master FP32 weights (4 bytes). Total = **12 to 16 bytes per parameter**! (e.g., 7B = 84 to 112 GB).\n",
            "4. **Activations**: Stored during the forward pass to compute gradients during the backward pass (depends on batch size and sequence length).\n",
            "\n",
            "**Total for Full Fine-Tuning 7B in FP16**: $\\approx 120\\text{ GB VRAM}$! That's why enterprise teams use multiple A100/H100 GPUs.\n",
            "\n",
            "### 💡 How we conquer this on 4GB VRAM:\n",
            "1. **Model Selection**: We use state-of-the-art compact models:\n",
            "   - `HuggingFaceTB/SmolLM2-135M-Instruct` (135M params $\\rightarrow$ weights take only ~270 MB!)\n",
            "   - `Qwen/Qwen2.5-0.5B-Instruct` (490M params $\\rightarrow$ weights take ~980 MB!)\n",
            "   - `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (1.1B params $\\rightarrow$ weights take ~2.2 GB!)\n",
            "2. **PEFT & LoRA (Day 3 & 4)**: We freeze 99% of weights and only train tiny adapter matrices (reducing optimizer memory by 99%!).\n",
            "3. **Quantization (Day 4)**: We compress weights to 4-bit NormalFloat (saving 75% weight memory).\n",
            "4. **Gradient Checkpointing**: We recompute activations on the fly instead of storing them in VRAM.\n"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Let's write a memory estimator function to inspect theoretical VRAM\n",
            "def calculate_memory_budget(num_params_millions, seq_length=512, batch_size=1, is_lora=False, lora_trainable_pct=0.01):\n",
            "    \"\"\"\n",
            "    Estimates VRAM requirements for training in FP16.\n",
            "    \"\"\"\n",
            "    num_params = num_params_millions * 1e6\n",
            "    \n",
            "    # Model weights in FP16 (2 bytes per param)\n",
            "    weights_mem = (num_params * 2) / (1024**3)\n",
            "    \n",
            "    if not is_lora:\n",
            "        # Full fine-tuning: Gradients (2 bytes) + AdamW (12 bytes)\n",
            "        trainable_params = num_params\n",
            "        grad_mem = (trainable_params * 2) / (1024**3)\n",
            "        adamw_mem = (trainable_params * 12) / (1024**3)\n",
            "    else:\n",
            "        # LoRA: Only trainable params need grads & optimizer states\n",
            "        trainable_params = num_params * lora_trainable_pct\n",
            "        grad_mem = (trainable_params * 2) / (1024**3)\n",
            "        adamw_mem = (trainable_params * 12) / (1024**3)\n",
            "        \n",
            "    # Rough estimate of activation memory with gradient checkpointing\n",
            "    activation_mem = (batch_size * seq_length * 1024 * 4) / (1024**3)\n",
            "    \n",
            "    total = weights_mem + grad_mem + adamw_mem + activation_mem\n",
            "    \n",
            "    return {\n",
            "        \"Model Weights (GB)\": round(weights_mem, 2),\n",
            "        \"Gradients (GB)\": round(grad_mem, 2),\n",
            "        \"Optimizer States (GB)\": round(adamw_mem, 2),\n",
            "        \"Activations Est. (GB)\": round(activation_mem, 2),\n",
            "        \"Estimated Total VRAM (GB)\": round(total, 2)\n",
            "    }\n",
            "\n",
            "print(\"=== Full Fine-Tuning 7B Model ===\")\n",
            "for k, v in calculate_memory_budget(7000, is_lora=False).items():\n",
            "    print(f\"  {k:28}: {v} GB\")\n",
            "\n",
            "print(\"\\n=== LoRA Fine-Tuning SmolLM2-135M on 4GB GPU ===\")\n",
            "for k, v in calculate_memory_budget(135, is_lora=True).items():\n",
            "    print(f\"  {k:28}: {v} GB\")\n",
            "\n",
            "print(\"\\n=== LoRA Fine-Tuning Qwen2.5-0.5B on 4GB GPU ===\")\n",
            "for k, v in calculate_memory_budget(490, is_lora=True).items():\n",
            "    print(f\"  {k:28}: {v} GB\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Causal Language Model (Auto-Regressive) Mechanics\n",
            "\n",
            "How does an LLM learn? \n",
            "Causal Language Modeling is simple yet profound: **Predict the next token given all prior tokens**.\n",
            "\n",
            "```\n",
            "Prompt : \"The capital of France is\"\n",
            "Target : \" Paris\"\n",
            "\n",
            "Tokens : [\"The\", \" capital\", \" of\", \" France\", \" is\", \" Paris\"]\n",
            "Inputs : [\"The\", \" capital\", \" of\", \" France\", \" is\"]\n",
            "Labels : [\" capital\", \" of\", \" France\", \" is\", \" Paris\"]\n",
            "```\n",
            "\n",
            "Notice how the **Labels** are shifted by 1 position to the right compared to the **Inputs**!\n",
            "- Input token at position $t$ predicts label token at position $t+1$.\n",
            "- PyTorch `CrossEntropyLoss` is computed across the vocabulary distribution.\n",
            "\n",
            "### The Causal Attention Mask\n",
            "To prevent the transformer from \"cheating\" by looking ahead into future tokens, a **lower-triangular attention mask** is applied:\n",
            "\n",
            "$$\\text{Mask} = \\begin{bmatrix} 1 & 0 & 0 & 0 \\\\ 1 & 1 & 0 & 0 \\\\ 1 & 1 & 1 & 0 \\\\ 1 & 1 & 1 & 1 \\end{bmatrix}$$\n",
            "\n",
            "Token 1 can only see Token 1. Token 3 can see Token 1, 2, and 3. Token 4 can see all 4 tokens."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 2: Hands-on Tokenizer Exploration\n",
            "from transformers import AutoTokenizer\n",
            "\n",
            "# We use SmolLM2-135M tokenizer: compact, fast, and modern\n",
            "model_id = \"HuggingFaceTB/SmolLM2-135M-Instruct\"\n",
            "\n",
            "print(f\"Loading tokenizer from '{model_id}'...\")\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_id)\n",
            "\n",
            "print(f\"Tokenizer type: {type(tokenizer).__name__}\")\n",
            "print(f\"Vocabulary size: {tokenizer.vocab_size:,}\")\n",
            "print(f\"BOS token: {tokenizer.bos_token} (ID: {tokenizer.bos_token_id})\")\n",
            "print(f\"EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})\")\n",
            "print(f\"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### ⚠️ The Critical \"PAD Token\" Pitfall in LLMs\n",
            "Many modern decoder-only LLMs (like LLaMA, Mistral, Qwen) do **not** have a dedicated `pad_token` by default because they were pre-trained as infinite text streams.\n",
            "\n",
            "If `tokenizer.pad_token is None`, attempting to batch sequences will throw an error:\n",
            "```python\n",
            "# The classic fix:\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "    tokenizer.pad_token_id = tokenizer.eos_token_id\n",
            "```\n",
            "\n",
            "### Padding Side: Left vs Right\n",
            "- **During Training**: Right padding is standard (`padding_side = 'right'`), with an attention mask of `0` on padded tokens so they are ignored by attention.\n",
            "- **During Batch Generation**: **Left padding** (`padding_side = 'left'`) is mandatory! If you pad on the right during generation, the new token would be generated after the padding tokens, destroying position embeddings."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Fix pad_token if missing and set padding side\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "    tokenizer.pad_token_id = tokenizer.eos_token_id\n",
            "\n",
            "tokenizer.padding_side = \"right\"\n",
            "\n",
            "sample_texts = [\n",
            "    \"Fine-tuning language models is exciting!\",\n",
            "    \"SmolLM2 is efficient for 4GB VRAM GPUs.\",\n",
            "    \"Hello!\"\n",
            "]\n",
            "\n",
            "# Tokenize with padding and truncation\n",
            "encoded = tokenizer(\n",
            "    sample_texts,\n",
            "    padding=True,\n",
            "    truncation=True,\n",
            "    max_length=16,\n",
            "    return_tensors=\"pt\"\n",
            ")\n",
            "\n",
            "print(\"Input IDs shape:\", encoded[\"input_ids\"].shape)\n",
            "print(\"Input IDs:\\n\", encoded[\"input_ids\"])\n",
            "print(\"\\nAttention Mask:\\n\", encoded[\"attention_mask\"])\n",
            "\n",
            "# Decode back to verify\n",
            "print(\"\\nDecoded tokens:\")\n",
            "for i, ids in enumerate(encoded[\"input_ids\"]):\n",
            "    decoded_text = tokenizer.decode(ids, skip_special_tokens=False)\n",
            "    print(f\"Text {i+1}: {decoded_text}\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Dynamic Padding & `DataCollatorForLanguageModeling`\n",
            "\n",
            "In naive tokenization, you pad the entire dataset to `max_length = 512`. But if the longest sentence in Batch 1 is only 48 tokens, padding to 512 wastes **90% of GPU compute and VRAM** on empty zero-padding computations!\n",
            "\n",
            "**Dynamic Padding** only pads each batch to the length of the *longest sample in that specific batch*.\n",
            "`DataCollatorForLanguageModeling` handles this dynamically while also cloning `input_ids` to `labels` and masking padding tokens with `-100`.\n",
            "\n",
            "### Why `-100` in Labels?\n",
            "PyTorch's `nn.CrossEntropyLoss(ignore_index=-100)` ignores any token with label `-100`. \n",
            "Padded tokens should never contribute to the gradient!"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "from transformers import DataCollatorForLanguageModeling\n",
            "\n",
            "# mlm=False means Causal LM (not Masked LM like BERT)\n",
            "data_collator = DataCollatorForLanguageModeling(\n",
            "    tokenizer=tokenizer,\n",
            "    mlm=False\n",
            ")\n",
            "\n",
            "# Simulate individual tokenized examples (unpadded)\n",
            "unpadded_examples = [\n",
            "    {\"input_ids\": tokenizer(\"Deep learning is awesome\")[\"input_ids\"]},\n",
            "    {\"input_ids\": tokenizer(\"We are learning LLM fine-tuning on our RTX 3050 GPU today!\")[\"input_ids\"]},\n",
            "]\n",
            "\n",
            "batch = data_collator(unpadded_examples)\n",
            "print(\"Batch input_ids shape:\", batch[\"input_ids\"].shape)\n",
            "print(\"Batch labels shape:   \", batch[\"labels\"].shape)\n",
            "print(\"\\nBatch labels tensor (note how padding tokens become -100):\\n\", batch[\"labels\"])\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Hands-on Challenge & Self-Check Quiz\n",
            "\n",
            "### 🧠 Self-Check Questions\n",
            "1. **Why does AdamW consume 12-16 bytes per parameter instead of 2 bytes?**\n",
            "   - *Answer*: AdamW maintains FP32 copies of the first moment ($m$), second moment ($v$), and FP32 master weights for numerical stability during gradient updates.\n",
            "2. **Why must `padding_side = 'left'` be used during batched generation?**\n",
            "   - *Answer*: If right-padded, the position indices of the next generated token would be shifted past meaningless pad tokens.\n",
            "3. **What is the significance of label `-100` in PyTorch?**\n",
            "   - *Answer*: It is the default `ignore_index` for `CrossEntropyLoss`, ensuring padding tokens do not affect loss or gradients.\n",
            "\n",
            "### 🛠️ Hands-on Exercise for Today\n",
            "Run the cell below to verify your tokenizer setup and test sequence length distribution for a mini-corpus."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Exercise: Analyze token length distribution to pick optimal max_seq_length\n",
            "corpus = [\n",
            "    \"Explain quantum computing in simple terms.\",\n",
            "    \"Write a Python function to check if a number is prime using trial division.\",\n",
            "    \"What is the difference between supervised fine-tuning and direct preference optimization?\",\n",
            "    \"The quick brown fox jumps over the lazy dog.\",\n",
            "    \"Convert this JSON object into a Pydantic model with validation rules.\"\n",
            "]\n",
            "\n",
            "token_lengths = [len(tokenizer.encode(text)) for text in corpus]\n",
            "\n",
            "print(\"Corpus token lengths:\", token_lengths)\n",
            "print(f\"Min length: {min(token_lengths)} | Max length: {max(token_lengths)} | Avg length: {sum(token_lengths)/len(token_lengths):.1f}\")\n",
            "\n",
            "# In 4GB VRAM fine-tuning, capping max_seq_length at 256 or 512 is crucial.\n",
            "print(\"\\nDay 1 Complete! Ready for Day 2: Dataset Engineering & Chat Templates.\")\n"
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day1_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_01_hf_foundations_tokenization.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
