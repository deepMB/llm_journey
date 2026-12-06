import json
from pathlib import Path

def get_day6_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# ⚖️ Day 6: Alignment & Direct Preference Optimization (DPO)\n",
            "\n",
            "Welcome to **Day 6**!\n",
            "\n",
            "Supervised Fine-Tuning (SFT) teaches an LLM *how to answer*. But SFT cannot easily teach it *what NOT to say*, how to avoid hallucination, or how to prefer concise, high-value responses over generic fluff.\n",
            "\n",
            "For this, we need **Preference Alignment**.\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Understand the difference between **SFT** and **Preference Alignment**.\n",
            "2. Understand why traditional **RLHF (PPO)** requires 4 models in memory and is impossible on consumer GPUs.\n",
            "3. Master **Direct Preference Optimization (DPO)** mathematics and why it eliminates the need for a separate reward model.\n",
            "4. Understand the **LoRA DPO Memory Trick**: How Hugging Face computes $\\pi_{ref}$ without loading a second model.\n",
            "5. Build a preference dataset (`prompt`, `chosen`, `rejected`).\n",
            "6. Train an aligned model using `trl.DPOTrainer`."
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Why SFT is Not Enough: The Alignment Problem\n",
            "\n",
            "In SFT, the model maximizes the log-likelihood of every token in the dataset:\n",
            "$$\\mathcal{L}_{\\text{SFT}} = - \\sum_{t} \\log P(y_t | y_{<t}, x)$$\n",
            "\n",
            "**The SFT Limitations:**\n",
            "1. **Imitation without discrimination**: If the training data contains a slightly flawed answer, the model imitates it with full confidence.\n",
            "2. **Mode Collapse & Sycophancy**: Models learn to tell the user whatever they want to hear rather than being truthful.\n",
            "3. **Verbosity bias**: SFT models frequently become overly chatty, adding unnecessary disclaimers.\n",
            "\n",
            "### RLHF (PPO) vs DPO\n",
            "\n",
            "#### The Traditional RLHF Paradigm (OpenAI InstructGPT, 2022):\n",
            "1. Collect comparisons ($y_w \\succ y_l$, winner vs loser).\n",
            "2. Train a separate **Reward Model** $r_\\psi(x, y)$ using Bradley-Terry preference loss.\n",
            "3. Optimize the policy $\\pi_\\theta$ using **PPO (Proximal Policy Optimization)** with KL penalty against a frozen reference model $\\pi_{\\text{ref}}$.\n",
            "\n",
            "💥 **Why RLHF fails on 4GB VRAM**:\n",
            "PPO requires holding **4 models in GPU memory** simultaneously:\n",
            "- Active Policy Model $\\pi_\\theta$\n",
            "- Value / Critic Model $V_\\phi$\n",
            "- Frozen Reference Model $\\pi_{\\text{ref}}$\n",
            "- Reward Model $r_\\psi$\n",
            "\n",
            "#### The DPO Revolution (Rafailov et al., Stanford 2023):\n",
            "DPO mathematically proved that the optimal policy under the Bradley-Terry preference model can be derived in **closed form** directly from the language model's own probabilities!\n",
            "\n",
            "$$\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta; \\pi_{\\text{ref}}) = - \\mathbb{E}_{(x, y_w, y_l)} \\left[ \\log \\sigma \\left( \\beta \\log \\frac{\\pi_\\theta(y_w | x)}{\\pi_{\\text{ref}}(y_w | x)} - \\beta \\log \\frac{\\pi_\\theta(y_l | x)}{\\pi_{\\text{ref}}(y_l | x)} \\right) \\right]$$\n",
            "\n",
            "Where:\n",
            "- $y_w$ is the **Chosen** (winner) response.\n",
            "- $y_l$ is the **Rejected** (loser) response.\n",
            "- $\\beta$ controls the strength of the KL penalty against $\\pi_{\\text{ref}}$ (typically $0.1$).\n",
            "- $\\sigma$ is the sigmoid function.\n",
            "\n",
            "**No reward model. No RL loop. No generation during training. Pure stable cross-entropy!**"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: DPO Preference Dataset Preparation\n",
            "import os\n",
            "import torch\n",
            "from datasets import Dataset\n",
            "from transformers import AutoTokenizer, AutoModelForCausalLM\n",
            "from peft import LoraConfig, TaskType\n",
            "from trl import DPOTrainer, DPOConfig\n",
            "\n",
            "# In DPO, every sample has 3 keys: prompt, chosen, rejected\n",
            "dpo_samples = [\n",
            "    {\n",
            "        \"prompt\": \"How do I check if a file exists in Python?\",\n",
            "        \"chosen\": \"Use `pathlib.Path('file.txt').is_file()` or `os.path.isfile('file.txt')`.\",\n",
            "        \"rejected\": \"Hello! That is a great question. In Python, which is a popular high-level interpreted programming language created by Guido van Rossum, you can check if a file exists using several different libraries. I hope this helps! Feel free to ask more!\"\n",
            "    },\n",
            "    {\n",
            "        \"prompt\": \"What is the capital of Australia?\",\n",
            "        \"chosen\": \"The capital of Australia is Canberra.\",\n",
            "        \"rejected\": \"The capital of Australia is Sydney because it is the largest city with the famous Opera House.\"\n",
            "    },\n",
            "    {\n",
            "        \"prompt\": \"How to get the last element of a list `items`?\",\n",
            "        \"chosen\": \"Use `items[-1]`.\",\n",
            "        \"rejected\": \"You can count the length of the list using `len(items)`, then subtract 1 to get index `len(items) - 1`, and then write a loop to reach that index.\"\n",
            "    },\n",
            "    {\n",
            "        \"prompt\": \"What does SQL stand for?\",\n",
            "        \"chosen\": \"Structured Query Language.\",\n",
            "        \"rejected\": \"Simple Question Language for querying databases.\"\n",
            "    }\n",
            "]\n",
            "\n",
            "dpo_dataset = Dataset.from_list(dpo_samples)\n",
            "print(f\"Loaded {len(dpo_dataset)} preference pairs.\")\n",
            "print(\"Sample Chosen:  \", dpo_dataset[0][\"chosen\"])\n",
            "print(\"Sample Rejected:\", dpo_dataset[0][\"rejected\"][:60] + \"...\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. The LoRA DPO Memory Trick for 4GB VRAM\n",
            "\n",
            "DPO requires both the active policy $\\pi_\\theta$ and the frozen reference model $\\pi_{\\text{ref}}$.\n",
            "Does that mean we have to load two models into our 4GB GPU?\n",
            "\n",
            "**No!**\n",
            "When using PEFT LoRA:\n",
            "- When the LoRA adapter is enabled: the model represents $\\pi_\\theta$.\n",
            "- When the LoRA adapter is disabled (`with model.disable_adapter():`): the exact same model weights represent $\\pi_{\\text{ref}}$!\n",
            "\n",
            "`DPOTrainer` leverages this natively when you do **not** pass a separate `ref_model`. It uses the exact same model in memory, cutting VRAM by 50%!"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 2: Load Tokenizer and Base Model\n",
            "model_id = \"HuggingFaceTB/SmolLM2-135M-Instruct\"\n",
            "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
            "\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_id)\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "\n",
            "model = AutoModelForCausalLM.from_pretrained(\n",
            "    model_id,\n",
            "    torch_dtype=torch.float16 if device == \"cuda\" else torch.float32,\n",
            "    low_cpu_mem_usage=True\n",
            ").to(device)\n",
            "\n",
            "peft_config = LoraConfig(\n",
            "    r=8,\n",
            "    lora_alpha=16,\n",
            "    lora_dropout=0.05,\n",
            "    target_modules=[\"q_proj\", \"v_proj\"],\n",
            "    bias=\"none\",\n",
            "    task_type=TaskType.CAUSAL_LM\n",
            ")\n",
            "\n",
            "print(\"Model and LoRA config ready for DPO.\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Training with `DPOTrainer`\n",
            "\n",
            "Let's configure `DPOConfig`:\n",
            "- `beta = 0.1`: The implicit reward temperature. Lower $\\beta$ allows the policy to diverge more from the reference model; higher $\\beta$ enforces adherence to the base model.\n",
            "- `max_length = 256` and `max_prompt_length = 128`: Keeps activation memory within 4GB VRAM."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 3: Configure DPO Training Arguments\n",
            "dpo_config = DPOConfig(\n",
            "    output_dir=\"./dpo_aligned_output\",\n",
            "    beta=0.1,\n",
            "    num_train_epochs=3,\n",
            "    per_device_train_batch_size=1,\n",
            "    gradient_accumulation_steps=4,\n",
            "    learning_rate=5e-5,               # DPO uses a smaller LR than SFT!\n",
            "    lr_scheduler_type=\"cosine\",\n",
            "    warmup_ratio=0.1,\n",
            "    fp16=(device == \"cuda\"),\n",
            "    max_length=256,\n",
            "    max_prompt_length=128,\n",
            "    save_strategy=\"no\",\n",
            "    logging_steps=1,\n",
            "    report_to=\"none\"\n",
            ")\n",
            "\n",
            "# Notice ref_model is set to None! DPOTrainer automatically shares the base model\n",
            "dpo_trainer = DPOTrainer(\n",
            "    model=model,\n",
            "    ref_model=None,\n",
            "    peft_config=peft_config,\n",
            "    args=dpo_config,\n",
            "    train_dataset=dpo_dataset,\n",
            "    tokenizer=tokenizer\n",
            ")\n",
            "\n",
            "print(\"Starting Direct Preference Optimization...\")\n",
            "dpo_trainer.train()\n",
            "print(\"DPO Alignment Complete!\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Understanding DPO Metrics\n",
            "\n",
            "During DPO training, the logger reports several key alignment metrics:\n",
            "1. **`rewards/chosen`**: The implicit reward score given to preferred responses (should increase).\n",
            "2. **`rewards/rejected`**: The implicit reward score given to dispreferred responses (should decrease).\n",
            "3. **`rewards/margins`**: $\\text{Reward}_{\\text{chosen}} - \\text{Reward}_{\\text{rejected}}$. This is the most crucial metric: it **must steadily increase**, indicating the model clearly prefers the winner over the loser!\n",
            "4. **`rewards/accuracies`**: The percentage of times the model assigns a higher implicit reward to the chosen sample."
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Self-Check Quiz\n",
            "\n",
            "1. **Why does DPO not require a separate reward model?**\n",
            "   - *Answer*: DPO mathematically reformulates the reward function in terms of the ratio of the policy probabilities to the reference probabilities $\\beta \\log(\\pi_\\theta / \\pi_{\\text{ref}})$, optimizing the policy directly on preference data with binary cross-entropy.\n",
            "2. **How does PEFT LoRA save 50% VRAM in DPOTrainer?**\n",
            "   - *Answer*: By temporarily disabling the LoRA adapter during forward passes to compute reference model probabilities $\\pi_{\\text{ref}}$, eliminating the need to load a second frozen model.\n",
            "3. **What does the $\\beta$ parameter control in DPO?**\n",
            "   - *Answer*: It controls the KL divergence penalty strength. A higher $\\beta$ keeps the model closer to the reference model; a lower $\\beta$ allows stronger adaptation to the preference dataset.\n",
            "\n",
            "### 🛠️ Up Next\n",
            "In **Day 7** (our final day!), we cover **Evaluation**, **Adapter Merging**, and converting our model to **GGUF format** for blazingly fast local inference in **Ollama / LM Studio** on your RTX 3050!"
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day6_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_06_preference_alignment_dpo.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
