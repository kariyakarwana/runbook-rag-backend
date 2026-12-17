import argparse
import json
from pathlib import Path
from statistics import mean, median


def format_rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A"

    percentage = numerator / denominator * 100
    return f"{numerator}/{denominator} ({percentage:.1f}%)"


def is_accepted(record: dict) -> bool:
    answer = record.get("answer")

    return (
        record.get("error") is None
        and isinstance(answer, str)
        and bool(answer.strip())
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize a saved generation evaluation report."
    )
    parser.add_argument(
        "report",
        type=Path,
        help="Path to a generation evaluation JSON report.",
    )
    args = parser.parse_args()

    try:
        report = json.loads(
            args.report.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"Could not read report: {exc}")

    if not isinstance(report, dict):
        parser.error("The report must contain a JSON object.")

    records = report.get("results")

    if (
        not isinstance(records, list)
        or not records
        or not all(isinstance(item, dict) for item in records)
    ):
        parser.error("The report must contain a nonempty results list.")

    accepted = [item for item in records if is_accepted(item)]

    # Older reports may not contain generation telemetry.
    traced = [
        item
        for item in records
        if isinstance(item.get("generation"), dict)
        and type(item["generation"].get("attempts")) is int
        and item["generation"]["attempts"] >= 0
    ]

    provider_attempted = [
        item
        for item in traced
        if item["generation"]["attempts"] > 0
    ]

    first_attempt_successes = [
        item
        for item in provider_attempted
        if item["generation"]["attempts"] == 1
        and is_accepted(item)
    ]

    repaired = [
        item
        for item in provider_attempted
        if item["generation"]["attempts"] > 1
    ]

    repaired_successes = [
        item for item in repaired if is_accepted(item)
    ]

    unanswerable = [
        item
        for item in records
        if item.get("expected_answerable") is False
    ]

    exact_abstentions = [
        item
        for item in unanswerable
        if is_accepted(item)
        and item.get("exact_abstention") is True
    ]

    accepted_latencies = [
        item["elapsed_seconds"]
        for item in accepted
        if type(item.get("elapsed_seconds")) in (int, float)
        and item["elapsed_seconds"] >= 0
    ]

    print(f"Report: {args.report.name}")
    print(f"Model: {report.get('model', 'unknown')}")

    chunking = report.get("chunking", {})

    print(
        "Chunking strategy: "
        f"{chunking.get('strategy', 'not recorded')}"
    )
    
    print(f"Recorded cases: {len(records)}")

    print(
        "Final technical acceptance: "
        f"{format_rate(len(accepted), len(records))}"
    )
    print(f"Failed or unusable results: {len(records) - len(accepted)}")

    print(
        "Cases with attempt telemetry: "
        f"{format_rate(len(traced), len(records))}"
    )
    print(
        "First-attempt acceptance among provider-attempted cases: "
        f"{format_rate(len(first_attempt_successes), len(provider_attempted))}"
    )
    print(
        "Repair usage among provider-attempted cases: "
        f"{format_rate(len(repaired), len(provider_attempted))}"
    )
    print(
        "Acceptance after repair among repaired cases: "
        f"{format_rate(len(repaired_successes), len(repaired))}"
    )

    total_calls = sum(
        item["generation"]["attempts"]
        for item in traced
    )
    print(f"Recorded provider-call attempts: {total_calls}")

    print(
        "Exact abstention on expected-unanswerable cases: "
        f"{format_rate(len(exact_abstentions), len(unanswerable))}"
    )

    if accepted_latencies:
        print(
            "Accepted-case mean latency: "
            f"{mean(accepted_latencies):.3f}s"
        )
        print(
            "Accepted-case median latency: "
            f"{median(accepted_latencies):.3f}s"
        )

    print("\nManual quality review")

    review_fields = (
        "grounded",
        "complete",
        "citations_support_claims",
        "appropriate_abstention",
    )

    for field in review_fields:
        ratings = []

        for item in accepted:
            review = item.get("review")
            value = review.get(field) if isinstance(review, dict) else None

            if type(value) is bool:
                ratings.append(value)

        print(
            f"{field}: "
            f"{format_rate(sum(ratings), len(ratings))}; "
            f"{len(ratings)} explicitly rated accepted cases"
        )

    print(
        "\nTechnical acceptance is not factual accuracy. "
        "Null review values are unrated or not applicable."
    )
    print(
        "Counts cover only recorded cases. "
        "A run stopped by an error may be incomplete."
    )


if __name__ == "__main__":
    main()