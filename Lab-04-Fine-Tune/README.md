# Lab 04 — Parameter-Efficient Fine-Tuning (QLoRA)

## Objective

Fine-tune a pre-trained instruction-tuned Small Language Model (`Qwen/Qwen2.5-0.5B-Instruct`) on domain-specific business Q&A pairs using QLoRA, and evaluate behavioral improvements on both seen and unseen prompts.

## Implementation Summary

- **Base Model & Quantization:** Loaded `Qwen/Qwen2.5-0.5B-Instruct` with `BitsAndBytesConfig` (`USE_QLORA = True`).
- **Custom Domain Dataset:** Created a supervised instruction dataset for a computer shop assistant persona (*TechNova Computers*) covering store policies, warranties, and customer support queries.
- **LoRA Configuration & Training:**
  - Configured `LoraConfig(r=16, ...)` via Hugging Face `peft`.
  - Fine-tuned using `trl.SFTTrainer` and `SFTConfig`.
- **Before/After Evaluation:** Compared base model answers against fine-tuned model answers on both **seen** (training) and **unseen** test questions.
- **Artifact Export:** Saved and packaged the trained adapter weights and tokenizer as `technova-lora-adapter.zip`.

## Contents

- `notebooks/labsheet04original.ipynb` — End-to-end QLoRA fine-tuning and base-vs-tuned comparison notebook.
- `notebooks/technova-lora-adapter.zip` — Exported LoRA adapter weights and tokenizer files.
- `screenshots/` — Training logs, GPU checks, and evaluation output screenshots.
