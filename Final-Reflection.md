# Final Reflection — LLM Practical Portfolio

**Student Name:** A.I. Jayawickrama  
**Student ID:** 10967089  
**Module:** PUSL 3205 — Large Language Models (NSBM Green University)  

---

## 1. Portfolio Progression Overview

Completing these six progressive labs provided a complete end-to-end perspective on how modern language AI systems evolved from statistical text classifiers to autonomous, tool-using agents:

1. **From Bag-of-Words to Contextual Understanding (Labs 01 & 03):**
   - Starting with classical ML in **Lab 01** (`CountVectorizer` + `LogisticRegression` / `LinearSVC` on UCI Sentiment data) highlighted both the speed and interpretability of linear models (inspecting positive/negative word coefficients) and their limitation: Bag-of-Words ignores word order and long-range semantics.
   - Building `TinyTransformer` from scratch in **Lab 03** (character-level tokenization, causal self-attention, validation perplexity on `TinyStories`, and Gradio deployment) bridged the gap between linear feature weights and autoregressive neural language modeling.

2. **Structured Prompting vs. Weight Adaptation (Labs 02 & 04):**
   - **Lab 02** demonstrated that a pre-trained LLM can act as a structured workflow engine when guided by explicit role framing, strict JSON schemas, scoring rubrics, and iterative critique loops — without modifying a single model weight.
   - **Lab 04** showed when prompting alone is not enough and how **QLoRA** (`Qwen/Qwen2.5-0.5B-Instruct` with `peft` `LoraConfig(r=16)` and 4-bit quantization via `bitsandbytes`) adapts model behavior to domain-specific Q&A (*TechNova Computers*) on consumer/Colab GPUs, generalizing from seen training examples to unseen customer queries.

3. **Grounding & Actionable Agency (Labs 05 & 06):**
   - **Lab 05** addressed LLM hallucination and stale knowledge by building a local **Hybrid RAG** assistant over NSBM academic handbooks. Combining dense semantic embeddings (`qwen3-embedding:0.6b` + ChromaDB) with lexical **BM25** via **Reciprocal Rank Fusion (RRF)** and lexical reranking improved the recorded answer-correctness proxy (`0.428` → `0.462`) and reduced average latency (`45.891 s` → `41.267 s`) over baseline dense RAG, while enforcing source and page citations.
   - **Lab 06** extended a local LLM (`llama3.2:3b` via Ollama + LangChain) beyond passive Q&A into an **autonomous tool-using agent** capable of AST-safe calculation, desktop automation (`pyautogui`), dual-tier memory (10-turn short-term buffer + persistent SQLite `memory.db`), local TF-IDF RAG over `knowledge/`, Google Calendar OAuth 2.0 integration, and Docker-based n8n workflows.

---

## 2. Key Technical Takeaways & Trade-offs

- **Choosing the Right Paradigm:** Classical ML (Lab 01) remains ideal for lightweight, high-throughput classification; Prompt Engineering (Lab 02) is fastest for rapid prototyping; QLoRA (Lab 04) shapes style and domain behavior; RAG (Lab 05) injects verifiable, updatable facts with citations; and Agents (Lab 06) connect reasoning to real-world tools and APIs.
- **Retrieval Quality Matters:** Dense embeddings handle paraphrased queries well, whereas BM25 is essential for exact identifiers such as module codes (e.g., `PUSL 3205`). Fusing both via RRF produces more reliable context for generation.
- **Security & Operational Hygiene:** Working with OAuth 2.0 integrations (Lab 06 Google Calendar) reinforced the importance of keeping `credentials.json` and `token.json` out of version control via `.gitignore`, and validating/constraining tool execution (such as AST-based expression parsing instead of `eval()`).

---

## 3. Limitations & Future Improvements

- **Evaluation Rigor:** In Lab 05, the token-overlap answer-correctness proxy can be complemented with human evaluation rubrics or LLM-as-a-judge metrics on a larger question set.
- **Cross-Encoder Reranking & OCR:** Upgrading the lightweight lexical reranker in Lab 05 to a cross-encoder and adding OCR preprocessing in Lab 06 would improve performance on complex or scanned university PDFs.
- **Safety Guardrails for Agents:** Adding explicit confirmation prompts before destructive file or GUI automation actions would make the Lab 06 desktop agent safer for everyday deployment.
