# Lab 05 — Hybrid RAG Pipeline (PUSL 3205 NSBM Student Assistant)

## Objective

Design, implement, and quantitatively evaluate a local Retrieval-Augmented Generation (RAG) assistant for NSBM university handbook PDFs, comparing a baseline dense retriever against an enhanced hybrid retrieval pipeline.

## Architecture & Enhancement

- **Baseline Mode:** Fixed-size chunking + ChromaDB dense semantic search (`qwen3-embedding:0.6b`) + Llama 3.2 (`llama3.2:3b`) generation.
- **Enhanced Hybrid Mode:**
  1. Dense vector retrieval via **ChromaDB** + Ollama embeddings.
  2. Lexical **BM25** retrieval for exact module codes, credits, and academic terms.
  3. **Reciprocal Rank Fusion (RRF)** to merge dense and sparse rankings.
  4. Lightweight lexical reranking based on question-term coverage.
  5. Evidence-grounded answers with source filename and page citations.

## Recorded Evaluation (`evaluate.py` / `experimental_results.csv`)

| Mode | Recall@5 | MRR | Answer-Correctness Proxy | Avg Latency |
|---|---:|---:|---:|---:|
| Baseline Dense RAG | 1.000 | 1.000 | 0.428 | 45.891 s |
| Enhanced Hybrid RAG | 1.000 | 1.000 | 0.462 | 41.267 s |

## Quick Start

```powershell
cd notebooks/labsheet5original
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
python ingest.py ./data --reset
streamlit run app.py
```

## Contents

- `notebooks/labsheet5original/` — Streamlit UI (`app.py`), ingestion (`ingest.py`), hybrid RAG (`rag_pipeline.py`), evaluation (`evaluate.py`), Mermaid diagram (`architecture.mmd`), and `TECHNICAL_REPORT.md`.
- `screenshots/` — Application UI and evaluation run screenshots.
