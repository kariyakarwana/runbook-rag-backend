import json
from pathlib import Path
from statistics import mean

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk
from app.retrieval.keyword import KeywordRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.semantic import SemanticRetriever

import argparse

from app.ingestion.section_chunker import chunk_document_by_section


BACKEND_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = BACKEND_ROOT / "data" / "evaluation" / "questions.json"
TOP_K = 3


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def contains_evidence(chunk: Chunk, evidence: dict) -> bool:
    return (
        chunk.source == evidence["source"]
        and normalize(evidence["text"]) in normalize(chunk.content)
    )


def score_results(
    retrieved_chunks: list[Chunk],
    evidence_items: list[dict],
) -> dict[str, float]:
    if not evidence_items:
        raise ValueError("Ranking metrics require an answerable question")

    covered_items: set[int] = set()
    first_relevant_rank = None

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        matching_items = {
            index
            for index, evidence in enumerate(evidence_items)
            if contains_evidence(chunk, evidence)
        }

        if matching_items and first_relevant_rank is None:
            first_relevant_rank = rank

        covered_items.update(matching_items)

    return {
        "hit": float(bool(covered_items)),
        "reciprocal_rank": (
            1.0 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        ),
        "coverage": len(covered_items) / len(evidence_items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare retrieval methods with a selected chunker."
    )
    parser.add_argument(
        "--chunking",
        choices=["word", "section"],
        default="word",
    )
    args = parser.parse_args()

    chunker = (
        chunk_document
        if args.chunking == "word"
        else chunk_document_by_section
    )

    questions = json.loads(
        QUESTIONS_PATH.read_text(encoding="utf-8")
    )

    if not questions or not any(item["evidence"] for item in questions):
        raise ValueError("Include at least one answerable question")

    documents = load_documents()
    documents_by_source = {
        document.source: document
        for document in documents
    }

    chunks: list[Chunk] = []

    for document in documents:
        chunks.extend(
            chunker(
                document,
                chunk_size=60,
                overlap=15,
            )
        )

    print(
        f"Chunking: {args.chunking} | "
        f"Documents: {len(documents)} | "
        f"Chunks: {len(chunks)}"
    )

    for question in questions:
        for evidence in question["evidence"]:
            document = documents_by_source.get(evidence["source"])

            if document is None:
                raise ValueError(
                    f"{question['id']}: unknown source {evidence['source']}"
                )

            expected_text = normalize(evidence["text"])

            if not expected_text:
                raise ValueError(
                    f"{question['id']}: evidence text must not be empty"
                )

            if expected_text not in normalize(document.content):
                raise ValueError(
                    f"{question['id']}: evidence is missing from its document"
                )

            if not any(
                contains_evidence(chunk, evidence)
                for chunk in chunks
            ):
                print(
                    f"WARNING: {question['id']} has evidence that is "
                    "not fully contained in a single chunk."
                )

    keyword = KeywordRetriever(chunks)
    semantic = SemanticRetriever(chunks)

    retrievers = {
        "keyword": keyword,
        "semantic": semantic,
        "hybrid": HybridRetriever(
            keyword=keyword,
            semantic=semantic,
            candidate_k=6,
            rank_constant=60,
        ),
    }

    for method, retriever in retrievers.items():
        print(f"\n=== {method.upper()} | top_k={TOP_K} ===")

        measurements = []
        unanswerable_returns = []

        for question in questions:
            results = retriever.search(
                question["query"],
                top_k=TOP_K,
            )

            retrieved_chunks = [result.chunk for result in results]

            if question["evidence"]:
                metrics = score_results(
                    retrieved_chunks,
                    question["evidence"],
                )
                measurements.append(metrics)

                print(
                    f"{question['id']}: "
                    f"hit={metrics['hit']:.0f}, "
                    f"RR={metrics['reciprocal_rank']:.3f}, "
                    f"coverage={metrics['coverage']:.3f}"
                )

            else:
                unanswerable_returns.append(bool(results))

                print(
                    f"{question['id']}: UNANSWERABLE, "
                    f"returned={len(results)}, "
                    f"top_score={results[0].score if results else None}"
                )

        print(
            f"\nHit@{TOP_K}: "
            f"{mean(item['hit'] for item in measurements):.3f}"
        )
        print(
            f"MRR@{TOP_K}: "
            f"{mean(item['reciprocal_rank'] for item in measurements):.3f}"
        )
        print(
            f"Evidence coverage@{TOP_K}: "
            f"{mean(item['coverage'] for item in measurements):.3f}"
        )

        if unanswerable_returns:
            print(
                "Unanswerable questions returning results: "
                f"{sum(unanswerable_returns)}/{len(unanswerable_returns)}"
            )


if __name__ == "__main__":
    main()