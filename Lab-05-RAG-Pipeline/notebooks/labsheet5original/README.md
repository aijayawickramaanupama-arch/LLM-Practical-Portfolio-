# PUSL 3205 RAG NSBM Student Assistant

A Streamlit RAG application that indexes NSBM PDF documents in ChromaDB and
answers questions with a local Ollama model.

## Enhanced retrieval

This implementation combines:

- Dense vector search in ChromaDB
- BM25 lexical search
- Reciprocal Rank Fusion
- Lexical reranking
- Source and page citations

The Streamlit sidebar allows switching between **Enhanced hybrid RAG** and
**Baseline dense RAG** for demonstration and comparison.

## Requirements

- Windows
- Python 3.12
- Ollama

## Setup

```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
ollama serve
```

Verify the Ollama service at `http://localhost:11434`.

## Run the web application

```powershell
streamlit run app.py
```

Upload one or more PDF files in the sidebar, select **Index uploaded PDFs**, and
ask questions in the chat box.

## Index PDFs from the terminal

Place PDFs in a `data` folder, then run:

```powershell
python ingest.py
```

To replace the existing index:

```powershell
python ingest.py ./data --reset
```

The command-line chat is also available:

```powershell
python rag_pipeline.py
```

## Evaluate the enhancement

Place the PDFs in `data`, rebuild the index, and run:

```powershell
python ingest.py ./data --reset
python evaluate.py
```

The evaluation dataset is in `evaluation_dataset.csv`. Results are written to
`experimental_results.csv`.
