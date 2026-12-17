import argparse

from app.generation.context import prepare_context
from app.generation.groq_client import GenerationError, generate_answer
from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import KeywordRetriever
from app.retrieval.semantic import SemanticRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question using retrieved engineering documents."
    )
    parser.add_argument("question")
    args = parser.parse_args()

    question = args.question.strip()

    if not question or len(question) > 1000:
        parser.error("Question must contain between 1 and 1,000 characters.")

    chunks: list[Chunk] = []

    for document in load_documents():
        chunks.extend(chunk_document(document))

    keyword = KeywordRetriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(keyword, semantic)

    results = hybrid.search(question, top_k=3)
    context = prepare_context([result.chunk for result in results])

    try:
        answer = generate_answer(question, context)
    except GenerationError as exc:
        parser.exit(status=1, message=f"\nGeneration failed: {exc}\n")

    print("\nANSWER\n")
    print(answer)

    print("\nSUPPLIED EVIDENCE\n")

    for source in context.sources:
        print(
            f"[{source.label}] {source.source} "
            f"| chunk {source.chunk_id[:12]}..."
        )

    print(f"\nOmitted unique chunks: {context.omitted_chunks}")


if __name__ == "__main__":
    main()