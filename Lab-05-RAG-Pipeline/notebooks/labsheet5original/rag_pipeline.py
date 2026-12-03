import argparse
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

T = TypeVar("T")


SYSTEM_PROMPT = """You are an NSBM student knowledge assistant.
Answer the question using only the provided document context.
If the answer is not present in the context, say:
"I could not find this information in the uploaded documents."
Do not invent details. Cite the source filename and page number when available."""


class SimpleBM25:
    def __init__(self, documents: list[str]) -> None:
        self.documents = documents
        self.tokenized = [self.tokenize(document) for document in documents]
        self.average_length = (
            sum(len(tokens) for tokens in self.tokenized) / len(self.tokenized)
            if self.tokenized
            else 1
        )
        frequencies = []
        document_frequency = {}
        for tokens in self.tokenized:
            counts = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            frequencies.append(counts)
            for token in counts:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        self.frequencies = frequencies
        self.document_frequency = document_frequency

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def search(self, query: str, k: int = 20) -> list[int]:
        if not self.documents:
            return []
        query_tokens = set(self.tokenize(query))
        scores = []
        document_count = len(self.documents)
        for index, counts in enumerate(self.frequencies):
            document_length = sum(counts.values())
            score = 0.0
            for token in query_tokens:
                frequency = counts.get(token, 0)
                if frequency == 0:
                    continue
                frequency_adjusted = (
                    document_count - self.document_frequency[token] + 0.5
                ) / (self.document_frequency[token] + 0.5)
                inverse_frequency = math.log(1 + frequency_adjusted)
                normalization = 1.2 * (
                    1 - 0.75
                    + 0.75 * document_length / max(self.average_length, 1)
                )
                score += inverse_frequency * (
                    frequency * (2.2) / (frequency + normalization)
                )
            scores.append((score, index))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [index for score, index in scores[:k] if score > 0]


class UniversityRAG:
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "university_documents",
        chat_model: str = "llama3.2:3b",
        embedding_model: str = "qwen3-embedding:0.6b",
    ) -> None:
        self.persist_directory = str(Path(persist_directory))
        self.collection_name = collection_name
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.llm = OllamaLLM(model=chat_model, temperature=0)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
            ]
        )
        self.vector_store = self._new_vector_store()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._refresh_bm25_index()

    def _new_vector_store(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    def _run_with_collection_recovery(
        self,
        operation: Callable[[], T],
    ) -> tuple[T, bool]:
        try:
            return operation(), False
        except NotFoundError:
            self.vector_store = self._new_vector_store()
            return operation(), True

    def _refresh_bm25_index(self) -> None:
        stored, _ = self._run_with_collection_recovery(
            lambda: self.vector_store.get(include=["documents", "metadatas"])
        )
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        self.corpus_documents = [
            Document(page_content=document, metadata=metadata or {})
            for document, metadata in zip(documents, metadatas)
        ]
        self.bm25 = SimpleBM25(documents)

    def ingest_pdf(self, pdf_path: str) -> int:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF files are supported: {path}")

        documents = PyMuPDFLoader(str(path)).load()
        chunks = self.splitter.split_documents(documents)
        for chunk in chunks:
            chunk.metadata["source"] = path.name

        if chunks:
            self._run_with_collection_recovery(
                lambda: self.vector_store.add_documents(chunks)
            )
            self._refresh_bm25_index()
        return len(chunks)

    def ingest_folder(self, folder: str) -> int:
        folder_path = Path(folder)
        total = 0
        for pdf_path in sorted(folder_path.glob("*.pdf")):
            total += self.ingest_pdf(str(pdf_path))
        return total

    def retrieve(
        self,
        question: str,
        k: int = 5,
        mode: str = "hybrid",
    ) -> list[Document]:
        candidate_count = max(k * 4, 20)
        if mode == "baseline":
            documents, recovered = self._run_with_collection_recovery(
                lambda: self.vector_store.similarity_search(question, k=k)
            )
            if recovered:
                self._refresh_bm25_index()
            return documents

        vector_documents, recovered = self._run_with_collection_recovery(
            lambda: self.vector_store.similarity_search(
                question, k=candidate_count
            )
        )
        if recovered:
            self._refresh_bm25_index()
        bm25_ids = self.bm25.search(question, k=candidate_count)
        fused_scores = {}

        for rank, document in enumerate(vector_documents):
            key = f"{document.metadata.get('source', '')}|{document.metadata.get('page', '')}|{document.page_content}"
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (60 + rank + 1)

        corpus_by_key = {
            f"{document.metadata.get('source', '')}|"
            f"{document.metadata.get('page', '')}|"
            f"{document.page_content}": document
            for document in self.corpus_documents
        }
        for rank, corpus_index in enumerate(bm25_ids):
            document = self.corpus_documents[corpus_index]
            key = f"{document.metadata.get('source', '')}|{document.metadata.get('page', '')}|{document.page_content}"
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (60 + rank + 1)

        query_terms = set(SimpleBM25.tokenize(question))
        reranked = []
        for key, rrf_score in fused_scores.items():
            document = corpus_by_key.get(key)
            if document is None:
                document = next(
                    (
                        vector_document
                        for vector_document in vector_documents
                        if f"{vector_document.metadata.get('source', '')}|"
                        f"{vector_document.metadata.get('page', '')}|"
                        f"{vector_document.page_content}" == key
                    ),
                    None,
                )
            if document is None:
                continue
            document_terms = set(SimpleBM25.tokenize(document.page_content))
            coverage = (
                len(query_terms.intersection(document_terms)) / len(query_terms)
                if query_terms
                else 0
            )
            reranked.append((rrf_score + 0.08 * coverage, document))

        reranked.sort(key=lambda item: (-item[0], item[1].page_content))
        return [document for _, document in reranked[:k]]

    def count_documents(self) -> int:
        count, recovered = self._run_with_collection_recovery(
            lambda: self.vector_store._collection.count()
        )
        if recovered:
            self._refresh_bm25_index()
        return count

    def ask(
        self,
        question: str,
        k: int = 5,
        mode: str = "hybrid",
    ) -> tuple[str, list[Document]]:
        question = question.strip()
        if not question:
            return "Please enter a question.", []
        if self.count_documents() == 0:
            return "No PDF documents have been indexed yet.", []

        retrieved = self.retrieve(question, k=k, mode=mode)
        context_parts = []
        for document in retrieved:
            source = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page")
            location = f"{source}, page {page + 1}" if isinstance(page, int) else source
            context_parts.append(f"[Source: {location}]\n{document.page_content}")

        prompt_text = self.prompt.format(
            context="\n\n".join(context_parts),
            question=question,
        )
        answer = self.llm.invoke(prompt_text)
        return str(answer).strip(), retrieved

    def reset(self) -> None:
        try:
            self.vector_store.delete_collection()
        except NotFoundError:
            pass
        self.vector_store = self._new_vector_store()
        self._refresh_bm25_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="University PDF RAG command-line chat")
    parser.add_argument("--pdf-folder", default="./data")
    parser.add_argument("--persist-directory", default="./chroma_db")
    args = parser.parse_args()

    rag = UniversityRAG(persist_directory=args.persist_directory)
    pdf_folder = Path(args.pdf_folder)
    if pdf_folder.exists():
        count = rag.ingest_folder(str(pdf_folder))
        print(f"Ingested chunks: {count}")
    else:
        print(f"No PDF folder found at {pdf_folder}. Add PDFs and run ingest.py.")

    print("🎓 NSBM Student AI Assistant (type 'exit' to quit)")
    while True:
        question = input("\nAsk a university question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        answer, sources = rag.ask(question)
        print(f"\nAnswer:\n{answer}")
        if sources:
            print("\nSources:")
            for source in sources:
                print(
                    f"- {source.metadata.get('source', 'Unknown')} "
                    f"(page {source.metadata.get('page', 0) + 1 if isinstance(source.metadata.get('page'), int) else 'unknown'})"
                )


if __name__ == "__main__":
    main()
