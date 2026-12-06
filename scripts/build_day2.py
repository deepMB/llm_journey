import json
from pathlib import Path

def get_day2_cells():
    cells = []
    
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 📊 Day 2: Dataset Engineering, Chat Templates & Loss Masking\n",
            "\n",
            "Welcome to **Day 2** of your LLM Fine-Tuning Journey!\n",
            "\n",
            "Yesterday, we explored tokenization and memory budgets. Today, we focus on the **single most critical factor** determining fine-tuning success: **The Dataset and How It Is Formatted**.\n",
            "\n",
            "### 🎯 Learning Goals for Today\n",
            "1. Understand the 3 major fine-tuning data formats: **Alpaca**, **ShareGPT**, and **ChatML**.\n",
            "2. Master **Hugging Face Chat Templates** (`tokenizer.apply_chat_template`) and their Jinja2 mechanics.\n",
            "3. Learn the gold-standard technique: **Prompt Loss Masking / Response-Only Training** (why calculating loss on user prompts degrades model quality).\n",
            "4. Apply response-only loss masking to ChatML examples.\n",
            "5. Efficient data processing with Hugging Face `datasets` (memory-mapped arrow tables to protect your **8GB System RAM**).\n",
            "6. Hands-on: Build and clean a custom instruction dataset from scratch."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 1: Imports and Setup\n",
            "from transformers import AutoTokenizer\n",
            "from datasets import Dataset, DatasetDict\n",
            "import torch\n",
            "\n",
            "model_id = \"HuggingFaceTB/SmolLM2-135M-Instruct\"\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_id)\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "\n",
            "print(\"Tokenizer loaded successfully:\", model_id)\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. The 3 Standard Dataset Formats\n",
            "\n",
            "### A. Alpaca Format (Single-Turn QA)\n",
            "Introduced by Stanford Alpaca. Great for basic task completion.\n",
            "```json\n",
            "{\n",
            "  \"instruction\": \"Translate the sentence to French.\",\n",
            "  \"input\": \"Good morning, how are you?\",\n",
            "  \"output\": \"Bonjour, comment allez-vous ?\"\n",
            "}\n",
            "```\n",
            "\n",
            "### B. ShareGPT Format (Multi-Turn Conversations)\n",
            "Common in Vicuna and OpenAssistant datasets.\n",
            "```json\n",
            "{\n",
            "  \"conversations\": [\n",
            "    {\"from\": \"human\", \"value\": \"What is recursion?\"},\n",
            "    {\"from\": \"gpt\", \"value\": \"Recursion is when a function calls itself...\"}\n",
            "  ]\n",
            "}\n",
            "```\n",
            "\n",
            "### C. ChatML / OpenAI Messages Format (Modern Standard ⭐)\n",
            "Supported natively by Hugging Face, OpenAI, Mistral, Qwen, and LLaMA 3.\n",
            "```json\n",
            "{\n",
            "  \"messages\": [\n",
            "    {\"role\": \"system\", \"content\": \"You are a helpful coding assistant.\"},\n",
            "    {\"role\": \"user\", \"content\": \"How do I reverse a list in Python?\"},\n",
            "    {\"role\": \"assistant\", \"content\": \"You can use `my_list[::-1]` or `my_list.reverse()`.\"} \n",
            "  ]\n",
            "}\n",
            "```"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 2: Creating a Realistic Synthetic Domain Dataset (ChatML)\n",
            "raw_data = [\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an expert Python performance engineer.\"},\n",
            "            {\"role\": \"user\", \"content\": \"Why is list lookup O(n) while dict lookup is O(1)?\"},\n",
            "            {\"role\": \"assistant\", \"content\": \"Lists store items contiguously and require sequential scanning (O(n)), whereas dictionaries use hash tables with hash functions to compute direct bucket indices, achieving average O(1) time complexity.\"}\n",
            "        ]\n",
            "    },\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an expert Python performance engineer.\"},\n",
            "            {\"role\": \"user\", \"content\": \"How do I optimize large data processing on low RAM systems?\"},\n",
            "            {\"role\": \"assistant\", \"content\": \"Use Python generators (`yield`), memory-mapped files (mmap or Hugging Face Arrow datasets), process in chunks with pandas/polars, and leverage slots in dataclasses to eliminate `__dict__` overhead.\"}\n",
            "        ]\n",
            "    },\n",
            "    {\n",
            "        \"messages\": [\n",
            "            {\"role\": \"system\", \"content\": \"You are an expert Python performance engineer.\"},\n",
            "            {\"role\": \"user\", \"content\": \"What does GIL stand for and how can I bypass it for CPU-heavy tasks?\"},\n",
            "            {\"role\": \"assistant\", \"content\": \"GIL stands for Global Interpreter Lock. To bypass it for CPU-bound tasks, use the `multiprocessing` module, C/Rust extensions, or Python 3.13+ free-threaded build (`--disable-gil`).\"}\n",
            "        ]\n",
            "    }\n",
            "]\n",
            "\n",
            "dataset = Dataset.from_list(raw_data)\n",
            "print(\"Created dataset with\", len(dataset), \"conversations.\")\n",
            "print(\"Sample:\", dataset[0][\"messages\"][1])\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Hugging Face Chat Templates (`apply_chat_template`)\n",
            "\n",
            "Every model family uses different special delimiter tokens to tell the model where a user prompt ends and an assistant response begins:\n",
            "- **ChatML**: `<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n...<|im_end|>`\n",
            "- **LLaMA 3**: `<|start_header_id|>user<|end_header_id|>\\n\\n...<|eot_id|>`\n",
            "- **Mistral**: `[INST] ... [/INST]`\n",
            "\n",
            "If you manually hardcode these strings, you risk mismatching the model's pre-trained format, causing severe degeneration!\n",
            "Hugging Face solved this by attaching a **Jinja2 Chat Template** directly to `tokenizer.chat_template`.\n",
            "\n",
            "Let's see it in action:"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 3: Inspect the Tokenizer's Built-in Chat Template\n",
            "print(\"=== Built-in Jinja2 Chat Template ===\")\n",
            "print(tokenizer.chat_template)\n",
            "\n",
            "# Format a conversation using apply_chat_template\n",
            "formatted_text = tokenizer.apply_chat_template(\n",
            "    dataset[0][\"messages\"],\n",
            "    tokenize=False,\n",
            "    add_generation_prompt=False\n",
            ")\n",
            "\n",
            "print(\"\\n=== Formatted Conversation String ===\")\n",
            "print(formatted_text)\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Notice `add_generation_prompt` Parameter:\n",
            "- When **Training**: `add_generation_prompt=False` because the assistant's response is already in the text.\n",
            "- When **Inference / Generation**: `add_generation_prompt=True` adds the trailing `<|im_start|>assistant\\n` so the model knows it is its turn to speak!"
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Comparison: Training prompt vs Inference prompt\n",
            "inference_messages = [\n",
            "    {\"role\": \"system\", \"content\": \"You are a helpful coding assistant.\"},\n",
            "    {\"role\": \"user\", \"content\": \"How do I write a decorator in Python?\"}\n",
            "]\n",
            "\n",
            "inference_prompt = tokenizer.apply_chat_template(\n",
            "    inference_messages,\n",
            "    tokenize=False,\n",
            "    add_generation_prompt=True\n",
            ")\n",
            "\n",
            "print(\"Inference Prompt ends with:\")\n",
            "print(repr(inference_prompt[-30:]))\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. The Gold Standard: Prompt Loss Masking (Response-Only Training)\n",
            "\n",
            "### ❌ The Naive Mistake:\n",
            "Most beginners train the model on the full string: System + User + Assistant.\n",
            "This computes cross-entropy loss on the **User** tokens too! \n",
            "\n",
            "**Why this is harmful:**\n",
            "1. The model wastes capacity memorizing how users ask questions.\n",
            "2. The model starts hallucinating both sides of the dialogue (generating fake `User:` questions during inference).\n",
            "3. Training loss is artificially low because user prompts are easy to predict.\n",
            "\n",
            "### ✅ The Solution: Mask the prompt with `-100`\n",
            "Set `labels = -100` for all tokens belonging to System and User.\n",
            "Only calculate loss on the tokens inside the **Assistant** response!\n",
            "\n",
            "The example below uses the single-assistant-response conversation above; multi-turn conversations need each assistant span masked separately.\n",
            "The example below builds these labels directly, so it does not depend on a TRL collator API that changes between versions."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 4: Hands-on Response-Only Loss Masking\n",
            "# In SmolLM2/ChatML, assistant responses start with this header.\n",
            "response_template = \"<|im_start|>assistant\\n\"\n",
            "\n",
            "# Tokenize the complete conversation and locate the assistant response.\n",
            "tokenized_sample = tokenizer(formatted_text, return_tensors=\"pt\")\n",
            "input_ids = tokenized_sample[\"input_ids\"]\n",
            "response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)\n",
            "token_ids = input_ids[0].tolist()\n",
            "response_header_start = next(\n",
            "    (\n",
            "        i\n",
            "        for i in range(len(token_ids) - len(response_template_ids) + 1)\n",
            "        if token_ids[i:i + len(response_template_ids)] == response_template_ids\n",
            "    ),\n",
            "    None,\n",
            ")\n",
            "if response_header_start is None:\n",
            "    raise ValueError(\"Assistant response header was not found in the tokenized sample.\")\n",
            "\n",
            "# Ignore the system, user, and assistant header tokens when calculating loss.\n",
            "response_start = response_header_start + len(response_template_ids)\n",
            "labels = input_ids.clone()\n",
            "labels[:, :response_start] = -100\n",
            "input_ids = input_ids[0]\n",
            "labels = labels[0]\n",
            "\n",
            "print(f\"Total tokens: {len(input_ids)}\")\n",
            "masked_tokens = (labels == -100).sum().item()\n",
            "trained_tokens = (labels != -100).sum().item()\n",
            "print(f\"Masked tokens (-100, zero loss): {masked_tokens}\")\n",
            "print(f\"Trained tokens (loss calculated): {trained_tokens}\")\n",
            "\n",
            "# Let's inspect the transition point\n",
            "print(\"\\nFirst 5 trained tokens decoded:\")\n",
            "trained_indices = (labels != -100).nonzero(as_tuple=True)[0]\n",
            "for idx in trained_indices[:5]:\n",
            "    token_str = tokenizer.decode(input_ids[idx])\n",
            "    print(f\"  Index {idx.item()}: {repr(token_str)} (Label: {labels[idx].item()})\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Dataset Processing for Low-RAM (8GB System RAM)\n",
            "\n",
            "When dealing with larger datasets (e.g. 100k examples), loading everything into Python memory will crash an 8GB RAM machine with an `Out Of Memory` or paging freeze.\n",
            "\n",
            "### Best Practices for 8GB RAM:\n",
            "1. **Never convert entire datasets to Python lists** (`list(dataset)` = RAM death!).\n",
            "2. Keep datasets in **Hugging Face Arrow format** (memory-mapped from disk: zero RAM consumption).\n",
            "3. Use `dataset.map()` with `batched=True` and `batch_size=1000`.\n",
            "4. Drop unused columns using `remove_columns`.\n",
            "5. Use `load_dataset(..., streaming=True)` for multi-gigabyte datasets."
        ]
    })

    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "# Step 5: Production-grade mapping pipeline\n",
            "def format_prompts(batch):\n",
            "    formatted_texts = []\n",
            "    for messages in batch[\"messages\"]:\n",
            "        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)\n",
            "        formatted_texts.append(text)\n",
            "    return {\"text\": formatted_texts}\n",
            "\n",
            "# Map over dataset\n",
            "processed_dataset = dataset.map(\n",
            "    format_prompts,\n",
            "    batched=True,\n",
            "    batch_size=2,\n",
            "    remove_columns=dataset.column_names\n",
            ")\n",
            "\n",
            "print(\"Processed dataset features:\", processed_dataset.features)\n",
            "print(\"Sample processed text:\")\n",
            "print(processed_dataset[0][\"text\"][:180] + \"...\")\n"
        ]
    })

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Self-Check Quiz & Challenge\n",
            "\n",
            "### 🧠 Self-Check Questions\n",
            "1. **Why should `add_generation_prompt` be `False` during training but `True` during inference?**\n",
            "   - *Answer*: During training, the prompt already contains the assistant's ground-truth answer. During inference, we need to append the `<|im_start|>assistant` header to prompt the model to generate the response.\n",
            "2. **What happens if you don't mask prompt tokens during fine-tuning?**\n",
            "   - *Answer*: The model calculates loss on user prompts, learning to generate user questions rather than strictly focusing on providing accurate assistant answers.\n",
            "3. **Why does Hugging Face `datasets` save RAM on 8GB machines?**\n",
            "   - *Answer*: It uses Apache Arrow memory-mapped files under the hood, reading data directly from disk pages on-demand without copying the full dataset into RAM.\n",
            "\n",
            "### 🛠️ Next Steps\n",
            "Tomorrow in **Day 3**, we will dive into **PEFT & LoRA (Low-Rank Adaptation)**: implementing LoRA from scratch in PyTorch, integrating Hugging Face `peft`, and understanding how it cuts VRAM usage by 90%!"
        ]
    })

    return cells

if __name__ == "__main__":
    notebook = {
        "cells": get_day2_cells(),
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    target = Path("e:/llm_journey/notebooks/day_02_dataset_engineering_chat_templates.ipynb")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created {target}")
