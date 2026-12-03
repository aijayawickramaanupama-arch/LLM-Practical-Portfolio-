import csv
import time
from pathlib import Path

from rag_pipeline import UniversityRAG


DATASET_PATH = Path("evaluation_dataset.csv")
RESULTS_PATH = Path("experimental_results.csv")


def normalized(text: str) -> set[str]:
    return {
        token
        for token in "".join(
            character.lower() if character.isalnum() else " "
            for character in text
        ).split()
        if len(token) > 2
    }


def answer_correctness(answer: str, reference: str) -> float:
    answer_tokens = normalized(answer)
    reference_tokens = normalized(reference)
    if not reference_tokens:
        return 1.0
    return len(answer_tokens.intersection(reference_tokens)) / len(reference_tokens)


def main() -> None:
    rag = UniversityRAG()
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as dataset_file:
        rows = list(csv.DictReader(dataset_file))

    results = []
    for mode in ("baseline", "hybrid"):
        reciprocal_rank = 0.0
        recall = 0.0
        correctness = 0.0
        latency = 0.0

        for row in rows:
            started = time.perf_counter()
            answer, sources = rag.ask(
                row["question"],
                k=5,
                mode=mode,
            )
            elapsed = time.perf_counter() - started
            latency += elapsed
            source_names = [
                str(source.metadata.get("source", ""))
                for source in sources
            ]
            supporting = row["supporting_document"]
            relevant_rank = next(
                (
                    rank
                    for rank, source_name in enumerate(source_names, start=1)
                    if supporting in source_name
                ),
                None,
            )
            if relevant_rank is not None:
                reciprocal_rank += 1.0 / relevant_rank
                recall += 1.0
            correctness += answer_correctness(answer, row["reference_answer"])

        count = len(rows)
        results.append(
            {
                "mode": mode,
                "Recall@5": recall / count if count else 0,
                "MRR": reciprocal_rank / count if count else 0,
                "answer_correctness": correctness / count if count else 0,
                "average_latency_seconds": latency / count if count else 0,
            }
        )

    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Evaluated {len(rows)} questions.")
    print(f"Results saved to {RESULTS_PATH}")
    for result in results:
        print(result)


if __name__ == "__main__":
    main()
