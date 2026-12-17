import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from app.generation.context import (
    SYSTEM_PROMPT,
    build_messages,
    prepare_context,
)
from app.generation.groq_client import (
    GenerationError,
    GenerationTrace,
    INSUFFICIENT_EVIDENCE,
    generate_answer,
)
from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_documents
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import KeywordRetriever
from app.retrieval.semantic import SemanticRetriever

from app.ingestion.section_chunker import chunk_document_by_section


BACKEND_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = BACKEND_ROOT / "data" / "evaluation" / "questions.json"
REPORTS_PATH = BACKEND_ROOT / "data" / "evaluation" / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record generated answers for manual quality evaluation."
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Question IDs to evaluate, for example q06 q07 q08.",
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

    if args.ids:
        requested_ids = set(args.ids)
        available_ids = {item["id"] for item in questions}
        unknown_ids = requested_ids - available_ids

        if unknown_ids:
            parser.error(
                f"Unknown question IDs: {', '.join(sorted(unknown_ids))}"
            )

        questions = [
            item
            for item in questions
            if item["id"] in requested_ids
        ]

    if not questions:
        parser.error("No questions were selected.")

    load_dotenv(BACKEND_ROOT / ".env", override=False)

    documents = load_documents()

    chunks = [
        chunk
        for document in documents
        for chunk in chunker(
            document,
            chunk_size=60,
            overlap=15,
        )
    ]

    keyword = KeywordRetriever(chunks)
    semantic = SemanticRetriever(chunks)

    hybrid = HybridRetriever(
        keyword=keyword,
        semantic=semantic,
        candidate_k=6,
        rank_constant=60,
    )

    REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    report_path = REPORTS_PATH / f"generation-{run_id}.json"

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        ).strip(),
        "retrieval": {
            "method": "hybrid-rrf",
            "top_k": 3,
            "candidate_k": 6,
            "rank_constant": 60,
        },
        "chunking": {
            "strategy": args.chunking,
            "chunk_size": 60,
            "overlap": 15,
            "document_count": len(documents),
            "chunk_count": len(chunks),
        },
        "system_prompt": SYSTEM_PROMPT,
        "results": [],
    }

    print(f"Selected questions: {len(questions)}")
    print("This evaluation uses real Groq requests.")

    print(
        f"Chunking: {args.chunking} | "
        f"Chunks: {len(chunks)}"
    )

    for question in questions:
        started = perf_counter()

        answer = None
        error = None
        rejected_answer = None
        context = None
        messages = None
        trace = GenerationTrace()

        try:
            matches = hybrid.search(
                question["query"],
                top_k=3,
            )

            context = prepare_context(
                [match.chunk for match in matches]
            )
            messages = build_messages(
                question["query"],
                context,
            )

            answer = generate_answer(
                question["query"],
                context,
                trace=trace,
            )

            if not isinstance(answer, str) or not answer.strip():
                raise GenerationError(
                    "Generation returned no usable answer text."
                )

        except GenerationError as exc:
            error = str(exc)
            rejected_answer = exc.rejected_answer

        except ValueError as exc:
            error = str(exc)

        record = {
            "id": question["id"],
            "question": question["query"],
            "expected_answerable": bool(question["evidence"]),
            "expected_evidence": question["evidence"],
            "answer": answer,
            "error": error,
            "rejected_answer": rejected_answer,
            "elapsed_seconds": round(
                perf_counter() - started,
                3,
            ),
            "exact_abstention": (
                answer == INSUFFICIENT_EVIDENCE
                if answer is not None
                else None
            ),
            "sources": (
                [asdict(source) for source in context.sources]
                if context is not None
                else []
            ),
            "omitted_chunks": (
                context.omitted_chunks
                if context is not None
                else None
            ),
            "messages": messages,
            "review": {
                "grounded": None,
                "complete": None,
                "citations_support_claims": None,
                "appropriate_abstention": None,
                "notes": "",
            },
            "generation": {
                "attempts": trace.attempts,
                "citation_failures": trace.citation_failures,
                "repair_attempted": trace.repair_attempted,
            },
        }

        report["results"].append(record)

        # Save after every question to preserve completed work.
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        outcome = "ERROR" if error is not None else "ANSWER"

        print(
            f"{question['id']}: {outcome} "
            f"({record['elapsed_seconds']:.3f}s) | "
            f"attempts={trace.attempts}, "
            f"citation_failures={trace.citation_failures}, "
            f"repair_attempted={trace.repair_attempted}"
        )

        print(error if error is not None else answer)

        if rejected_answer is not None:
            print("Rejected output — diagnostic only:")
            print(repr(rejected_answer))

        print()

        # Stop on failures instead of repeatedly sending failing requests.
        if error is not None:
            print("Stopped after an error. Completed results were saved.")
            break

    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()