# Enhanced NSBM RAG Technical Report

## Enhancement

The application uses a hybrid retrieval architecture:

1. Dense semantic retrieval through Ollama embeddings and ChromaDB.
2. BM25 lexical retrieval for exact module codes, names, credits, and terminology.
3. Reciprocal Rank Fusion (RRF) to combine both rankings.
4. Lightweight lexical reranking using question-term coverage.
5. Evidence-grounded generation by Llama 3.2, with filename and page citations.

## Baseline

The baseline uses fixed-size text chunking, dense vector retrieval, and direct top-k
similarity search.

## Proposed Architecture

See `architecture.mmd`.

## Evaluation

Run the ingestion and evaluation:

```powershell
python ingest.py ./data --reset
python evaluate.py
```

The dataset is stored in `evaluation_dataset.csv`. Experimental outputs are written
to `experimental_results.csv`. The script reports Recall@5, MRR, answer-term
correctness, and average retrieval-and-answer latency for baseline and hybrid modes.

## Recorded Experimental Results

The initial dataset run produced:

| Mode | Recall@5 | MRR | Answer-correctness proxy | Average latency |
|---|---:|---:|---:|---:|
| Baseline dense RAG | 1.000 | 1.000 | 0.428 | 45.891 seconds |
| Enhanced hybrid RAG | 1.000 | 1.000 | 0.462 | 41.267 seconds |

Both approaches retrieved supporting documents for every evaluated question.
Hybrid retrieval improved the answer-correctness proxy and reduced average latency
in this run. These results are dataset-specific and should be expanded and judged
with a human rubric before general academic conclusions.

## Findings and Limitations

The BM25 component is effective for exact module codes and names, while dense
retrieval remains useful for paraphrased questions. RRF reduces dependence on one
retrieval method. The lexical reranker is computationally inexpensive but is less
powerful than a trained cross-encoder. Answer correctness is a token-overlap
proxy, not a human correctness judgment. Long PDFs may require larger page-aware
chunking or parent-child retrieval for further improvement.
