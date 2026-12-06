import json
from pathlib import Path

def get_day3_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🧠 Day 3: PEFT & LoRA (Low-Rank Adaptation) - From Scratch to Hugging Face\n",
            "\n",
            "Welcome to **Day 3**! Today is where the magic happens.\n",
            "\n",
            "Full fine-tuning of an LLM requires storing gradients and optimizer states for billions of parameters, which is mathematically impossible on consumer hardware. **LoRA (Low-Rank Adaptation)** made it possible to fine-tune state-of-the-art models on a 4GB GPU.\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Deeply understand the **Mathematical Intuition of LoRA** ($W = W_0 + \\frac{\\alpha}{r} BA$).\n",
            "2. Understand why $A$ is Gaussian initialized and $B$ is zero-initialized.\n",
            "3. Code a **LoRA layer from scratch** in pure PyTorch to understand what is happening under the hood.\n",
            "4. Master Hugging Face `peft` (`LoraConfig`, `get_peft_model`, `print_trainable_parameters`).\n",
            "5. Understand target modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).\n",
            "6. Run a training step on `SmolLM2-135M` and observe that trainable parameters drop to **< 1%**!"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. The Mathematical Foundation of LoRA\n",
            "\n",
            "In traditional fine-tuning, the model weights $W_0 \\in \\mathbb{R}^{d \\times k}$ are updated directly:\n",
            "$$W = W_0 + \\Delta W$$\n",
            "Here, $\\Delta W \\in \\mathbb{R}^{d \\times k}$ has the exact same massive dimension as $W_0$.\n",
            "\n",
            "### The Low-Rank Hypothesis (Aghajanyan et al., 2020; Hu et al., 2021)\n",
            "When an LLM is fine-tuned on a downstream domain task, the weight update matrix $\\Delta W$ has a very low **intrinsic rank**.\n",
            "This means the essential updates reside in a tiny subspace!\n",
            "\n",
            "Therefore, LoRA decomposes $\\Delta W$ into two low-rank matrices:\n",
            "$$\\Delta W = \\frac{\\alpha}{r} (B \\times A)$$\n",
            "Where:\n",
            "- $W_0 \\in \\mathbb{R}^{d \\times k}$ (Original pre-trained weights — **FROZEN**, requires NO gradients and NO optimizer states!)\n",
            "- $A \\in \\mathbb{R}^{r \\times k}$ (Down-projection matrix, initialized with Gaussian random $\\mathcal{N}(0, \\sigma^2)$)\n",
            "- $B \\in \\mathbb{R}^{d \\times r}$ (Up-projection matrix, initialized to **ALL ZEROS**)\n",
            "- $r \\ll \\min(d, k)$ is the **Rank** (typically $r = 8$ or $r = 16$)\n",
            "- $\\alpha$ is a constant scaling factor (typically $\\alpha = 16$ or $2 \\times r$)\n",
            "\n",
            "```\n",
            "                Output h = W0*x + (alpha/r)*B*A*x\n",
            "                          ▲\n",
            "                          │ (+)\n",
            "                   ┌──────┴──────┐\n",
            "                   │             │\n",
            "             W0 * x (Frozen)   (alpha/r) * B * (A * x)\n",
            "                   │             ▲\n",
            "                   │             │ [B: d x r] (Zeros at init)\n",
            "                   │             │\n",
            "                   │         Intermediate (r dimensions)\n",
            "                   │             ▲\n",
            "                   │             │ [A: r x k] (Gaussian init)\n",
            "                   └──────┬──────┘\n",
            "                          │\n",
            "                       Input x\n",
            "```\n",
            "\n",
            "### Why is $B$ initialized to 0 and $A$ to Gaussian?\n",
            "Because at step $t=0$:\n",
            "$$\\Delta W = B \\times A = 0 \\times A = 0$$\n",
            "Hence, $W = W_0 + 0 = W_0$. The model starts **exactly** with its pre-trained behavior without any initial perturbation!"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: LoRA From Scratch in Pure PyTorch\n",
            "import math\n",
            "import torch\n",
            "import torch.nn as nn\n",
            "\n",
            "class LoRALinear(nn.Module):\n",
            "    def __init__(self, in_features, out_features, r=8, lora_alpha=16, lora_dropout=0.05):\n",
            "        super().__init__()\n",
            "        # 1. The original base linear layer (Frozen)\n",
            "        self.base_layer = nn.Linear(in_features, out_features, bias=False)\n",
            "        self.base_layer.weight.requires_grad = False  # Freeze!\n",
            "        \n",
            "        # 2. LoRA hyperparameters\n",
            "        self.r = r\n",
            "        self.lora_alpha = lora_alpha\n",
            "        self.scaling = lora_alpha / r\n",
            "        self.dropout = nn.Dropout(p=lora_dropout)\n",
            "        \n",
            "        # 3. Low-rank matrices A and B\n",
            "        self.lora_A = nn.Parameter(torch.empty(r, in_features))\n",
            "        self.lora_B = nn.Parameter(torch.empty(out_features, r))\n",
            "        \n",
            "        # 4. Strict Initialization\n",
            "        # A is Gaussian initialized\n",
            "        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))\n",
            "        # B is ZERO initialized so Delta W = 0 initially\n",
            "        nn.init.zeros_(self.lora_B)\n",
            "        \n",
            "    def forward(self, x):\n",
            "        # Base forward pass\n",
            "        base_out = self.base_layer(x)\n",
            "        \n",
            "        # LoRA forward pass: x -> Dropout -> A -> B * scaling\n",
            "        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T * self.scaling\n",
            "        \n",
            "        return base_out + lora_out\n",
            "\n",
            "# Verify the implementation\n",
            "in_dim, out_dim = 4096, 4096\n",
            "lora_layer = LoRALinear(in_dim, out_dim, r=8, lora_alpha=16)\n",
            "\n",
            "x = torch.randn(2, in_dim)\n",
            "with torch.no_grad():\n",
            "    base_output = lora_layer.base_layer(x)\n",
            "    total_output = lora_layer(x)\n",
            "\n",
            "# At initialization, output should be identical to base_layer output!\n",
            "diff = torch.norm(total_output - base_output).item()\n",
            "print(f\"Difference between Base and LoRA at initialization: {diff:.8f}\")\n",
            "assert diff == 0.0, \"LoRA output must match base output at step 0!\"\n",
            "\n",
            "base_params = in_dim * out_dim\n",
            "trainable_params = (8 * in_dim) + (out_dim * 8)\n",
            "print(f\"Base Parameters:      {base_params:,}\")\n",
            "print(f\"Trainable Parameters: {trainable_params:,} ({trainable_params/base_params*100:.2f}% of base)\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. LoRA with Hugging Face `peft` Library\n",
            "\n",
            "Now that we understand the math and mechanics, we use Hugging Face's official `peft` (Parameter-Efficient Fine-Tuning) library.\n",
            "\n",
            "### Key Configuration Parameters (`LoraConfig`):\n",
            "1. **`r` (Rank)**: Dimension of the low-rank subspace (typically `8` or `16`). Larger $r$ adds capacity but increases VRAM.\n",
            "2. **`lora_alpha`**: Scaling factor (typically $2 \\times r$, e.g., $16$ or $32$).\n",
            "3. **`target_modules`**: Which linear layers to attach LoRA to:\n",
            "   - Attention projections: `[\"q_proj\", \"v_proj\", \"k_proj\", \"o_proj\"]`\n",
            "   - MLP projections: `[\"gate_proj\", \"up_proj\", \"down_proj\"]`\n",
            "   - Best practice: Targeting **all linear layers** gives superior benchmark results compared to only `q_proj` and `v_proj`!\n",
            "4. **`lora_dropout`**: Dropout applied to LoRA inputs (usually `0.05` or `0.1` to prevent overfitting on small datasets).\n",
            "5. **`bias`**: Set to `\"none\"` (recommended) to avoid training biases."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 2: Load Model and Attach PEFT LoRA\n",
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n",
            "from peft import LoraConfig, get_peft_model, TaskType\n",
            "\n",
            "model_id = \"HuggingFaceTB/SmolLM2-135M-Instruct\"\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_id)\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "\n",
            "print(\"Loading base model in FP16...\")\n",
            "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
            "model = AutoModelForCausalLM.from_pretrained(\n",
            "    model_id,\n",
            "    torch_dtype=torch.float16 if device == \"cuda\" else torch.float32,\n",
            "    low_cpu_mem_usage=True\n",
            ").to(device)\n",
            "\n",
            "# Configure LoRA\n",
            "peft_config = LoraConfig(\n",
            "    task_type=TaskType.CAUSAL_LM,\n",
            "    r=8,\n",
            "    lora_alpha=16,\n",
            "    lora_dropout=0.05,\n",
            "    target_modules=[\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"],\n",
            "    bias=\"none\"\n",
            ")\n",
            "\n",
            "model = get_peft_model(model, peft_config)\n",
            "model.print_trainable_parameters()\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Running a Real Forward & Backward Training Step\n",
            "\n",
            "Let's pass a batch of data through the model, compute cross-entropy loss, compute gradients via `.backward()`, and perform an optimizer step.\n",
            "\n",
            "Observe:\n",
            "- Only the LoRA adapter matrices receive gradients!\n",
            "- The base weights remain completely untouched."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 3: Train loop execution\n",
            "from torch.optim import AdamW\n",
            "\n",
            "# Notice we only pass trainable parameters to AdamW!\n",
            "# This is why optimizer memory drops from gigabytes to megabytes!\n",
            "optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)\n",
            "\n",
            "# Prepare sample input\n",
            "sample_prompt = \"<|im_start|>user\\nWhat is Python?<|im_end|>\\n<|im_start|>assistant\\nPython is a high-level programming language.<|im_end|>\"\n",
            "inputs = tokenizer(sample_prompt, return_tensors=\"pt\").to(device)\n",
            "inputs[\"labels\"] = inputs[\"input_ids\"].clone()\n",
            "\n",
            "model.train()\n",
            "print(\"Starting 3 mini-training iterations...\")\n",
            "for step in range(3):\n",
            "    optimizer.zero_grad()\n",
            "    outputs = model(**inputs)\n",
            "    loss = outputs.loss\n",
            "    loss.backward()\n",
            "    optimizer.step()\n",
            "    print(f\"  Step {step+1} Loss: {loss.item():.4f}\")\n",
            "\n",
            "# Verify gradients: Base weights should have grad=None, LoRA should have grad!=None\n",
            "has_base_grad = any(p.grad is not None for name, p in model.named_parameters() if \"lora_\" not in name)\n",
            "has_lora_grad = any(p.grad is not None for name, p in model.named_parameters() if \"lora_\" in name)\n",
            "\n",
            "print(f\"\\nBase parameters received gradients: {has_base_grad} (Expected: False)\")\n",
            "print(f\"LoRA parameters received gradients:  {has_lora_grad} (Expected: True)\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Saving and Inspecting the LoRA Adapter\n",
            "\n",
            "When you save a LoRA fine-tuned model, you do **NOT** need to save the multi-gigabyte base model!\n",
            "You only save:\n",
            "1. `adapter_config.json` (hyperparameters like rank $r$ and target modules).\n",
            "2. `adapter_model.safetensors` (the tiny $A$ and $B$ weights — usually only **5 to 50 Megabytes**!).\n",
            "\n",
            "Let's save and inspect it:"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "import os\n",
            "\n",
            "save_path = \"./saved_adapter_day3\"\n",
            "model.save_pretrained(save_path)\n",
            "tokenizer.save_pretrained(save_path)\n",
            "\n",
            "print(f\"Adapter saved to {save_path}.\")\n",
            "for f in os.listdir(save_path):\n",
            "    size_kb = os.path.getsize(os.path.join(save_path, f)) / 1024\n",
            "    print(f\"  File: {f:30} Size: {size_kb:.2f} KB\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Self-Check Quiz\n",
            "\n",
            "1. **Why does LoRA set $B = 0$ at initialization?**\n",
            "   - *Answer*: Because $\\Delta W = B \\times A = 0 \\times A = 0$, guaranteeing that model output at step 0 is 100% identical to the base pre-trained model.\n",
            "2. **What is the purpose of the scaling factor $\\alpha / r$?**\n",
            "   - *Answer*: It stabilizes gradient scale so that if you experiment with different values of rank $r$, you don't need to retune the learning rate from scratch.\n",
            "3. **What happens to optimizer memory during LoRA?**\n",
            "   - *Answer*: AdamW only stores momentum and variance for trainable parameters (LoRA adapters). Because trainable parameters are <1% of total parameters, optimizer VRAM usage drops by over 99%!\n",
            "\n",
            "### 🛠️ Up Next\n",
            "In **Day 4**, we combine LoRA with **Quantization (QLoRA)** to fit 1B-3B models comfortably onto our 4GB RTX 3050 GPU!"
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day3_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_03_peft_and_lora_from_scratch_to_hf.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
