import json
from pathlib import Path

def get_day5_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🎯 Day 5: Supervised Fine-Tuning (SFT) with TRL (`SFTTrainer`)\n",
            "\n",
            "Welcome to **Day 5**!\n",
            "\n",
            "Over the previous 4 days, you mastered tokenization, dataset formatting, LoRA math, and quantization. Today, we bring everything together into a **complete, end-to-end Supervised Fine-Tuning (SFT) project** using Hugging Face's industry-standard **TRL (Transformer Reinforcement Learning)** library.\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Learn why `SFTTrainer` is preferred over standard `Trainer` for LLM instruction tuning.\n",
            "2. Configure `SFTConfig` for low-memory environments.\n",
            "3. Understand **Sequence Packing** (`packing=True`) and when to use it.\n",
            "4. Build an end-to-end practical project: **Natural Language $\\rightarrow$ Structured JSON Extractor**.\n",
            "5. Train the model, track loss progression, and compare **Before vs After** generation quality!"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Why TRL's `SFTTrainer`?\n",
            "\n",
            "The classic Hugging Face `Trainer` was built for classification and encoder models. For modern LLMs, `trl.SFTTrainer` provides:\n",
            "- **Native PEFT Integration**: Simply pass `peft_config=LoraConfig(...)` and it manages adapter injection, freezing, and saving automatically.\n",
            "- **Direct Chat Format Support**: Handles `messages` dictionaries and Jinja2 templates without manual tokenization loops.\n",
            "- **Sequence Packing**: Rather than padding each sample with hundreds of wasteful `<pad>` tokens, packing concatenates multiple short conversations into a single sequence of `max_seq_length` separated by `<eos>`, speeding up training by 2x to 5x!\n",
            "- **Dataset Field Formatting**: Seamless mapping with `formatting_func` or `dataset_text_field`."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: Environment & Task Dataset Creation\n",
            "import os\n",
            "import json\n",
            "import torch\n",
            "from datasets import Dataset\n",
            "from transformers import AutoTokenizer, AutoModelForCausalLM\n",
            "from peft import LoraConfig, TaskType\n",
            "from trl import SFTTrainer, SFTConfig\n",
            "\n",
            "# Task: Natural Language to Structured JSON Extractor\n",
            "# The model must extract: {name, product, issue, urgency}\n",
            "train_samples = [\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an AI assistant that extracts customer support tickets into JSON with keys: name, product, issue, urgency (Low/Medium/High).\"},\n",
            "            {\"role\": \"user\", \"content\": \"Hi, I am Sarah Miller. My Ultrabook 15 keyboard stopped typing after the firmware update. It is urgent because I have a client presentation tomorrow!\"},\n",
            "            {\"role\": \"assistant\", \"content\": '{\"name\": \"Sarah Miller\", \"product\": \"Ultrabook 15\", \"issue\": \"Keyboard stopped typing after firmware update\", \"urgency\": \"High\"}'}\n",
            "        ]\n",
            "    },\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an AI assistant that extracts customer support tickets into JSON with keys: name, product, issue, urgency (Low/Medium/High).\"},\n",
            "            {\"role\": \"user\", \"content\": \"Hello, this is Dave from accounting. Our CloudSync app is showing error 403 on login. Not a rush, just wanted to report it.\"},\n",
            "            {\"role\": \"assistant\", \"content\": '{\"name\": \"Dave\", \"product\": \"CloudSync\", \"issue\": \"Error 403 on login\", \"urgency\": \"Low\"}'}\n",
            "        ]\n",
            "    },\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an AI assistant that extracts customer support tickets into JSON with keys: name, product, issue, urgency (Low/Medium/High).\"},\n",
            "            {\"role\": \"user\", \"content\": \"Alex here. The SoundBlast Pro headphones will not connect to Bluetooth. Please assist.\"},\n",
            "            {\"role\": \"assistant\", \"content\": '{\"name\": \"Alex\", \"product\": \"SoundBlast Pro\", \"issue\": \"Bluetooth connection failure\", \"urgency\": \"Medium\"}'}\n",
            "        ]\n",
            "    },\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an AI assistant that extracts customer support tickets into JSON with keys: name, product, issue, urgency (Low/Medium/High).\"},\n",
            "            {\"role\": \"user\", \"content\": \"Hey, my name is Priya Patel. The QuickPay checkout terminal is rebooting constantly during payments! Customers are waiting!\"},\n",
            "            {\"role\": \"assistant\", \"content\": '{\"name\": \"Priya Patel\", \"product\": \"QuickPay terminal\", \"issue\": \"Rebooting during payments\", \"urgency\": \"High\"}'}\n",
            "        ]\n",
            "    },\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an AI assistant that extracts customer support tickets into JSON with keys: name, product, issue, urgency (Low/Medium/High).\"},\n",
            "            {\"role\": \"user\", \"content\": \"Carlos Gomez here. Just wondering if SmartWatch 4 comes in blue color? No issue, just a question.\"},\n",
            "            {\"role\": \"assistant\", \"content\": '{\"name\": \"Carlos Gomez\", \"product\": \"SmartWatch 4\", \"issue\": \"Inquiry about blue color variant\", \"urgency\": \"Low\"}'}\n",
            "        ]\n",
            "    }\n",
            "]\n",
            "\n",
            "train_dataset = Dataset.from_list(train_samples)\n",
            "print(f\"Loaded {len(train_dataset)} training examples.\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Testing the Base Model (Before Fine-Tuning)\n",
            "\n",
            "Let's see how the pre-trained model responds to a new prompt before any fine-tuning."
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
            "tokenizer.padding_side = \"right\"\n",
            "\n",
            "model = AutoModelForCausalLM.from_pretrained(\n",
            "    model_id,\n",
            "    torch_dtype=torch.float16 if device == \"cuda\" else torch.float32,\n",
            "    low_cpu_mem_usage=True\n",
            ").to(device)\n",
            "\n",
            "test_messages = [\n",
            "    {\"role\": \"system\", \"content\": \"You are an AI assistant that extracts customer support tickets into JSON with keys: name, product, issue, urgency (Low/Medium/High).\"},\n",
            "    {\"role\": \"user\", \"content\": \"Hi team, this is Michael Chang. The BatteryPack 2000 is overheating while charging my phone! This feels dangerous.\"}\n",
            "]\n",
            "\n",
            "test_prompt = tokenizer.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)\n",
            "inputs = tokenizer(test_prompt, return_tensors=\"pt\").to(device)\n",
            "\n",
            "print(\"=== Generation BEFORE Fine-Tuning ===\")\n",
            "with torch.no_grad():\n",
            "    output_tokens = model.generate(\n",
            "        **inputs,\n",
            "        max_new_tokens=64,\n",
            "        temperature=0.1,\n",
            "        do_sample=False,\n",
            "        pad_token_id=tokenizer.eos_token_id\n",
            "    )\n",
            "response = tokenizer.decode(output_tokens[0][inputs[\"input_ids\"].shape[1]:], skip_special_tokens=True)\n",
            "print(response.strip())\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Configuring LoRA and `SFTTrainer` for 4GB VRAM\n",
            "\n",
            "We now define:\n",
            "1. **`LoraConfig`**: Rank 8, alpha 16, targeting linear projections.\n",
            "2. **`SFTConfig`**: Batch size 1, gradient accumulation 4, max_seq_length 256, fp16 enabled."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 3: Configure PEFT & SFTConfig\n",
            "peft_config = LoraConfig(\n",
            "    r=8,\n",
            "    lora_alpha=16,\n",
            "    lora_dropout=0.05,\n",
            "    target_modules=[\"q_proj\", \"v_proj\"],\n",
            "    bias=\"none\",\n",
            "    task_type=TaskType.CAUSAL_LM\n",
            ")\n",
            "\n",
            "sft_config = SFTConfig(\n",
            "    output_dir=\"./sft_json_extractor\",\n",
            "    num_train_epochs=5,\n",
            "    per_device_train_batch_size=1,\n",
            "    gradient_accumulation_steps=4,\n",
            "    learning_rate=3e-4,\n",
            "    lr_scheduler_type=\"cosine\",\n",
            "    warmup_ratio=0.1,\n",
            "    fp16=(device == \"cuda\"),\n",
            "    logging_steps=2,\n",
            "    save_strategy=\"no\",\n",
            "    max_seq_length=256,\n",
            "    dataset_text_field=None,       # Since we format via chat_template\n",
            "    packing=False,\n",
            "    report_to=\"none\"\n",
            ")\n",
            "\n",
            "# Format dataset with chat template\n",
            "def format_chatml(example):\n",
            "    return {\"text\": tokenizer.apply_chat_template(example[\"messages\"], tokenize=False, add_generation_prompt=False)}\n",
            "\n",
            "formatted_train = train_dataset.map(format_chatml)\n",
            "print(\"Sample formatted text for SFTTrainer:\")\n",
            "print(formatted_train[0][\"text\"][:150] + \"...\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Training with `SFTTrainer`\n",
            "\n",
            "Now let's launch the trainer! Notice how fast this executes on our compact model, using minimal VRAM."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 4: Run Training\n",
            "trainer = SFTTrainer(\n",
            "    model=model,\n",
            "    train_dataset=formatted_train,\n",
            "    dataset_text_field=\"text\",\n",
            "    peft_config=peft_config,\n",
            "    tokenizer=tokenizer,\n",
            "    args=sft_config\n",
            ")\n",
            "\n",
            "print(\"Starting Supervised Fine-Tuning...\")\n",
            "train_result = trainer.train()\n",
            "print(\"Training Complete!\")\n",
            "print(f\"Global steps: {train_result.global_step} | Final Loss: {train_result.training_loss:.4f}\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Testing the Fine-Tuned Model (After SFT)\n",
            "\n",
            "Let's test the exact same prompt we evaluated in Step 2. Notice how the model now outputs the required JSON structure cleanly!"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 5: Inference After Fine-Tuning\n",
            "model.eval()\n",
            "print(\"=== Generation AFTER Fine-Tuning ===\")\n",
            "with torch.no_grad():\n",
            "    output_tokens = model.generate(\n",
            "        **inputs,\n",
            "        max_new_tokens=64,\n",
            "        temperature=0.1,\n",
            "        do_sample=False,\n",
            "        pad_token_id=tokenizer.eos_token_id\n",
            "    )\n",
            "\n",
            "response = tokenizer.decode(output_tokens[0][inputs[\"input_ids\"].shape[1]:], skip_special_tokens=True)\n",
            "print(response.strip())\n",
            "\n",
            "# Attempt to parse as valid JSON\n",
            "try:\n",
            "    parsed = json.loads(response.strip())\n",
            "    print(\"\\nSUCCESS: Model produced valid JSON!\")\n",
            "    print(json.dumps(parsed, indent=2))\n",
            "except Exception as e:\n",
            "    print(f\"\\nJSON parse check: {e}\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Self-Check Quiz\n",
            "\n",
            "1. **What is the advantage of `packing=True` in `SFTConfig`?**\n",
            "   - *Answer*: It concatenates multiple short training samples into a single sequence up to `max_seq_length`, eliminating redundant padding tokens and speeding up training.\n",
            "2. **Why is `save_strategy=\"no\"` or `save_total_limit=2` important on an 8GB RAM / 4GB VRAM machine?**\n",
            "   - *Answer*: If every step saves a full checkpoint without limits, disk space fills up rapidly and I/O thrashing exhausts system RAM.\n",
            "3. **What learning rate schedule works best for SFT with LoRA?**\n",
            "   - *Answer*: Cosine decay with a 5-10% warm-up ratio.\n",
            "\n",
            "### 🛠️ Up Next\n",
            "In **Day 6**, we explore **Preference Alignment (DPO - Direct Preference Optimization)** to align our model with human preferences without needing a separate reward model!"
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day5_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_05_sft_trainer_with_trl.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
