# LLM Fine-Tuning with Unsloth

Five notebooks that walk through the main ways to train and adapt a small language model, using **[Unsloth](https://unsloth.ai)** for fast, memory-efficient training on a single Colab GPU.

| # | Technique | What it covers |
|---|---|---|
| 1 | **Full fine-tuning** | Updating all weights of SmolLM2-135M on a chat/coding dataset |
| 2 | **LoRA fine-tuning** | Parameter-efficient training of the same model with low-rank adapters |
| 3 | **Preference-based RL** | Training on `prompt` / `chosen` / `rejected` pairs, RLHF-style |
| 4 | **GRPO reasoning training** | Group Relative Policy Optimization to improve step-by-step reasoning |
| 5 | **Continued pretraining** | Extending a base model to a new language or domain |

**Tech:** Python · PyTorch · Hugging Face Transformers · TRL · Unsloth · LoRA / PEFT · Google Colab (GPU)

---

## 1. Full fine-tuning (SmolLM2-135M)

Full fine-tuning of SmolLM2-135M on a chat or coding dataset: chat templates, input formatting, training parameters, and evaluation.

[Open in Colab](https://colab.research.google.com/drive/1doJ0bfPEusTuhUE58Tx4T6LPqnsXbjbF?usp=sharing)

## 2. LoRA fine-tuning (SmolLM2-135M)

Parameter-efficient fine-tuning with LoRA on the same dataset as notebook 1, so the two approaches can be compared: rank, alpha, dropout, merging adapters, and inference.

[Open in Colab](https://colab.research.google.com/drive/18Pjr2Wo5I5ZuYKpjqCEPK3JpxKKhidMY?usp=sharing)

## 3. Reinforcement learning with preference data

Training on a dataset of prompts with a preferred (`chosen`) and a worse (`rejected`) response, so the model learns which answers people prefer.

[Open in Colab](https://colab.research.google.com/drive/1sRI0rp_zxLRwH2WAVZMODoI7F7Nk4EjX?usp=sharing)

## 4. GRPO reasoning training

Training a reasoning model with GRPO (Group Relative Policy Optimization): the model generates several candidate answers per problem, and each is scored relative to the group.

[Open in Colab](https://colab.research.google.com/drive/16zcn-BjCOjlQA00aIz_0GiMSsB5Ws3NB?usp=sharing)

## 5. Continued pretraining (new language / domain)

Continued pretraining of a base model on new-language or new-domain text: tokenizer behavior, learning new vocabulary, and inference before vs. after.

[Open in Colab](https://colab.research.google.com/drive/1U2D0teeGbIJ68RZSe_MYlmjV38aYLmId?usp=sharing)

---

## Running the notebooks

Open any notebook in Google Colab, select a GPU runtime (**Runtime → Change runtime type → T4 GPU**), and run all cells. Unsloth is installed in the first cell.

---

🔗 **See also:** [llm-finetuning-dpo-orpo-ollama](https://github.com/rutuja-patil24/llm-finetuning-dpo-orpo-ollama): fine-tuning for chat, coding, sentiment and summarization, DPO/ORPO preference alignment, and export to Ollama

---

Built for CMPE 297 (Special Topics), MS Software Engineering, San José State University, following Unsloth's training workflows.
