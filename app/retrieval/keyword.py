import argparse
import re
from dataclasses import dataclass

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk


STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "can",
        "do",
        "does",
        "for",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
    }
)


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())

    return {word for word in words if word not in STOP_WORDS}


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...]


class KeywordRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._index = [
            (chunk, tokenize(chunk.content))
            for chunk in chunks
        ]

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_terms = tokenize(query)

        if not query_terms:
            return []

        results: list[SearchResult] = []

        for chunk, chunk_terms in self._index:
            matched_terms = query_terms & chunk_terms

            if not matched_terms:
                continue

            score = len(matched_terms) / len(query_terms)

            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    matched_terms=tuple(sorted(matched_terms)),
                )
            )

        results.sort(
            key=lambda result: (
                -result.score,
                result.chunk.source,
                result.chunk.chunk_index,
                result.chunk.chunk_id,
            )
        )

        return results[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search engineering documents using keyword coverage."
    )
    parser.add_argument("query", help="Question or keywords to search for")
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Maximum number of results to return",
    )
    args = parser.parse_args()

    chunks: list[Chunk] = []

    for document in load_documents():
        chunks.extend(chunk_document(document))

    retriever = KeywordRetriever(chunks)
    results = retriever.search(args.query, top_k=args.top_k)

    print(f"Indexed {len(chunks)} chunks")
    print(f"Query: {args.query}")

    if not results:
        print("\nNo keyword matches found.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank} | Score: {result.score:.3f}")
        print(f"Source: {result.chunk.source}")
        print(f"Title: {result.chunk.title}")
        print(f"Chunk index: {result.chunk.chunk_index}")
        print(f"Matched terms: {', '.join(result.matched_terms)}")
        print(result.chunk.content)
        print("-" * 60)


if __name__ == "__main__":
    main()