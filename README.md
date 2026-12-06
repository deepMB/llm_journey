# 🚀 7-Day LLM Fine-Tuning Journey

> Master LLM fine-tuning using the Hugging Face ecosystem on consumer hardware (**8 GB System RAM + NVIDIA RTX 3050 4 GB VRAM**).

---

## 📅 Roadmap Overview

| Day | Topic | Key Concepts | Notebook Link |
|:---:|---|---|:---:|
| **01** | **HF Foundations & Tokenization** | VRAM math, Causal LM shifting, Attention Masks, Padding rules, `DataCollatorForLanguageModeling` | [Day 1 Notebook](file:///e:/llm_journey/notebooks/day_01_hf_foundations_tokenization.ipynb) |
| **02** | **Dataset Engineering & Chat Templates** | Alpaca, ShareGPT, ChatML, Jinja2 Chat Templates, Prompt Loss Masking (`DataCollatorForCompletionOnlyLM`) | [Day 2 Notebook](file:///e:/llm_journey/notebooks/day_02_dataset_engineering_chat_templates.ipynb) |
| **03** | **PEFT & LoRA Deep Dive** | Low-Rank Math ($W_0 + \frac{\alpha}{r}BA$), Pure PyTorch LoRA from scratch, Hugging Face `peft` | [Day 3 Notebook](file:///e:/llm_journey/notebooks/day_03_peft_and_lora_from_scratch_to_hf.ipynb) |
| **04** | **Quantization & QLoRA for 4GB VRAM** | FP16 vs INT8 vs NF4, Double Quantization, Paged Optimizers, Gradient Checkpointing & Accumulation | [Day 4 Notebook](file:///e:/llm_journey/notebooks/day_04_quantization_and_qlora_4gb_vram.ipynb) |
| **05** | **Supervised Fine-Tuning with TRL** | `SFTTrainer`, `SFTConfig`, End-to-end task (JSON Extractor), loss tracking, Before vs After eval | [Day 5 Notebook](file:///e:/llm_journey/notebooks/day_05_sft_trainer_with_trl.ipynb) |
| **06** | **Preference Alignment (DPO)** | Limitations of SFT, RLHF (PPO) vs DPO math, LoRA reference model trick, `DPOTrainer` | [Day 6 Notebook](file:///e:/llm_journey/notebooks/day_06_preference_alignment_dpo.ipynb) |
| **07** | **Evaluation, Merge & GGUF Deployment** | Perplexity, `merge_and_unload()`, GGUF quantization, Ollama `Modelfile` & local chat | [Day 7 Notebook](file:///e:/llm_journey/notebooks/day_07_evaluation_merge_gguf_deployment.ipynb) |

---

## ⚙️ The 4GB VRAM & 8GB RAM Survival Guide

Fine-tuning on a 4GB GPU requires deliberate architectural choices. Follow these 5 golden rules:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        4GB VRAM GOLDEN RULES                           │
├──────────────────────────┬─────────────────────────────────────────────┤
│ 1. Model Choice          │ SmolLM2-135M (Fast iteration)               │
│                          │ Qwen2.5-0.5B (Capable domain reasoning)     │
│                          │ TinyLlama-1.1B (With 4-bit QLoRA)           │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 2. Micro-Batch Sizing    │ per_device_train_batch_size = 1             │
│                          │ gradient_accumulation_steps = 4 or 8        │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 3. Memory Reducers       │ gradient_checkpointing = True (cuts 70% mem)│
│                          │ fp16 = True (cuts 50% weight & grad memory) │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 4. Max Sequence Length   │ max_seq_length = 256 or 512                 │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 5. 8GB RAM Safeguard     │ Use HF Arrow datasets, avoid list(dataset)  │
│                          │ Set save_total_limit = 2                    │
└──────────────────────────┴─────────────────────────────────────────────┘
```

---

## 🛠️ Windows + RTX 3050 Quickstart

### 1. Create a Python Virtual Environment
We recommend **Python 3.11** or **3.12** for optimal CUDA wheel compatibility on Windows:

```powershell
# Open PowerShell in e:\llm_journey
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install PyTorch with CUDA 12.4
Ensure PyTorch uses your RTX 3050 rather than falling back to CPU:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Verify GPU availability:
```powershell
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

### 3. Install Hugging Face Fine-Tuning Libraries
```powershell
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook
```powershell
jupyter notebook
```
Navigate to the `notebooks/` folder and begin with [day_01_hf_foundations_tokenization.ipynb](file:///e:/llm_journey/notebooks/day_01_hf_foundations_tokenization.ipynb)!

---

## 📁 Repository Structure

```
llm_journey/
│
├── notebooks/
│   ├── day_01_hf_foundations_tokenization.ipynb
│   ├── day_02_dataset_engineering_chat_templates.ipynb
│   ├── day_03_peft_and_lora_from_scratch_to_hf.ipynb
│   ├── day_04_quantization_and_qlora_4gb_vram.ipynb
│   ├── day_05_sft_trainer_with_trl.ipynb
│   ├── day_06_preference_alignment_dpo.ipynb
│   └── day_07_evaluation_merge_gguf_deployment.ipynb
│
├── scripts/
│   ├── build_day1.py
│   ├── build_day2.py
│   ├── build_day3.py
│   ├── build_day4.py
│   ├── build_day5.py
│   ├── build_day6.py
│   └── build_day7.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 🧠 Key Technical Highlights

1. **Prompt Loss Masking (Response-Only Loss)**:
   Beginners often compute loss on user inputs. We show how setting prompt tokens to `-100` forces the model to learn only assistant responses, preventing generation hallucinations.

2. **LoRA Math from Scratch**:
   Before importing `peft`, you will code a `LoRALinear` module in pure PyTorch:
   $$h = W_0 x + \frac{\alpha}{r} (B \cdot A) x$$
   Understanding why $B = 0$ at step 0 ensures pre-trained behavior is never broken at initialization.

3. **QLoRA Mechanics**:
   Learn how NormalFloat4 (NF4) and double quantization compress 1B-3B models so they comfortably fit inside your 4GB VRAM budget.

4. **DPO Without Reward Models**:
   Direct Preference Optimization (DPO) replaces unstable RLHF (PPO) with clean closed-form cross-entropy loss, using the LoRA disabled mode as the implicit reference model $\pi_{\text{ref}}$.

5. **Local Deployment**:
   Merge trained adapters into base weights and export to GGUF format for instant zero-latency chat inside **Ollama** or **LM Studio**.
