import argparse
from pathlib import Path

from rag_pipeline import UniversityRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest one or more university PDFs")
    parser.add_argument("pdf_folder", nargs="?", default="./data")
    parser.add_argument("--reset", action="store_true", help="Clear the existing index first")
    args = parser.parse_args()

    rag = UniversityRAG()
    if args.reset:
        rag.reset()
        print("Cleared the existing vector index.")

    folder = Path(args.pdf_folder)
    if not folder.exists():
        raise SystemExit(f"PDF folder does not exist: {folder}")

    chunk_count = rag.ingest_folder(str(folder))
    document_count = len(list(folder.glob("*.pdf")))
    print(f"Ingested {document_count} PDF(s) into {rag.persist_directory}.")
    print(f"Created {chunk_count} text chunk(s).")


if __name__ == "__main__":
    main()
