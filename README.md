# LLM Practical Portfolio

A structured practical portfolio documenting six progressive hands-on labs covering classical NLP machine learning, structured LLM prompting, transformer architecture from scratch, parameter-efficient fine-tuning (QLoRA), hybrid Retrieval-Augmented Generation (RAG), and local tool-using AI agents.

## Student Details

- **Name:** A.I. Jayawickrama
- **Student ID:** 10967089
- **Module:** PUSL 3205 — Large Language Models (NSBM Green University)

---

## Portfolio Overview

| Lab | Topic | Key Technologies & Artifacts | Folder |
|---|---|---|---|
| **Lab 01** | Classical ML for Text Sentiment | Python, scikit-learn (`CountVectorizer`, `LogisticRegression`, `LinearSVC`), UCI Sentiment Dataset | [Lab-01-Machine-Learning](./Lab-01-Machine-Learning) |
| **Lab 02** | LLMs in Everyday Life & Product Design | Multi-step JSON prompting, ideation scoring, UI/pitch generation, prompt logging | [Lab-02-LLM-Everyday-Life](./Lab-02-LLM-Everyday-Life) |
| **Lab 03** | Tiny Transformer from Scratch | PyTorch character-level Transformer, `TinyStories`, perplexity evaluation, Gradio UI | [Lab-03-Tiny-Transformer](./Lab-03-Tiny-Transformer) |
| **Lab 04** | Parameter-Efficient Fine-Tuning (QLoRA) | `Qwen/Qwen2.5-0.5B-Instruct`, PEFT LoRA (`r=16`), `bitsandbytes`, `trl` (`SFTTrainer`) | [Lab-04-Fine-Tune](./Lab-04-Fine-Tune) |
| **Lab 05** | Hybrid RAG Pipeline (NSBM Assistant) | Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`), ChromaDB, BM25, RRF, Streamlit | [Lab-05-RAG-Pipeline](./Lab-05-RAG-Pipeline) |
| **Lab 06** | Local Tool-Using AI Agent | LangChain, Ollama (`llama3.2:3b`), SQLite memory, TF-IDF RAG, Google Calendar OAuth, n8n | [Lab-06-AI-Agents](./Lab-06-AI-Agents) |

---

## Repository Structure

```text
LLM-Practical-Portfolio/
├── README.md
├── Final-Reflection.md
├── .gitignore
├── Lab-01-Machine-Learning/
│   ├── README.md
│   ├── notebook/
│   └── screenshots/
├── Lab-02-LLM-Everyday-Life/
│   ├── README.md
│   ├── group-activity/
│   └── screenshots/
├── Lab-03-Tiny-Transformer/
│   ├── README.md
│   ├── notebooks/
│   └── results/
├── Lab-04-Fine-Tune/
│   ├── README.md
│   ├── notebooks/
│   └── screenshots/
├── Lab-05-RAG-Pipeline/
│   ├── README.md
│   ├── notebooks/labsheet5original/
│   └── screenshots/
└── Lab-06-AI-Agents/
    ├── README.md
    ├── notebooks/labsheet6/labsheet6/
    └── screenshots/
```

---

## Security & Environment Notes

- Sensitive OAuth files (`credentials.json`, `token.json`), environment files (`.env`), Python caches (`__pycache__/`), and Jupyter checkpoints (`.ipynb_checkpoints/`) are excluded via `.gitignore`.
- Labs 05 and 06 run locally with **Ollama** (`http://localhost:11434`); see each lab's `README.md` for setup and execution instructions.
- See [Final-Reflection.md](./Final-Reflection.md) for the consolidated learning reflection across all six labs.
