import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.generation.context import ContextSource, PreparedContext
from app.generation.groq_client import (
    GenerationError,
    GenerationTrace,
    INSUFFICIENT_EVIDENCE,
    generate_answer,
)


def make_completion(
    content: str,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    """Create a fake provider response with the fields our code reads."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


class GenerationFlowTests(unittest.TestCase):
    def setUp(self):
        self.context = PreparedContext(
            sources=(
                ContextSource(
                    label="S1",
                    chunk_id="test-chunk",
                    source="incidents.md",
                    title="Incident Response",
                    content=(
                        "The incident owner must approve "
                        "a production rollback."
                    ),
                ),
            ),
            omitted_chunks=0,
        )

        # Prevent reading the real .env file.
        self.enterContext(
            patch("app.generation.groq_client.load_dotenv")
        )

        # Use fake configuration during each test.
        self.enterContext(
            patch.dict(
                "os.environ",
                {
                    "GROQ_API_KEY": "test-key-not-real",
                    "GROQ_MODEL": "test-model",
                },
            )
        )

        # Replace the SDK client so no real network requests occur.
        self.groq_constructor = self.enterContext(
            patch("app.generation.groq_client.Groq")
        )

        self.client = (
            self.groq_constructor.return_value
            .__enter__.return_value
        )
        self.create = self.client.chat.completions.create

    def test_valid_answer_is_returned_without_retry(self):
        expected = "The incident owner approves rollback. [S1]"
        self.create.return_value = make_completion(expected)

        answer = generate_answer(
            "Who approves a rollback?",
            self.context,
        )

        self.assertEqual(answer, expected)
        self.create.assert_called_once()

    def test_alternate_brackets_are_normalized(self):
        self.create.return_value = make_completion(
            "The incident owner approves rollback. \u3010S1\u3011"
        )

        answer = generate_answer(
            "Who approves a rollback?",
            self.context,
        )

        self.assertEqual(
            answer,
            "The incident owner approves rollback. [S1]",
        )
        self.create.assert_called_once()

    def test_missing_citations_trigger_one_repair(self):
        expected = "The incident owner approves rollback. [S1]"

        self.create.side_effect = [
            make_completion(
                "The incident owner approves rollback."
            ),
            make_completion(expected),
        ]

        answer = generate_answer(
            "Who approves a rollback?",
            self.context,
        )

        self.assertEqual(answer, expected)
        self.assertEqual(self.create.call_count, 2)

        repair_messages = self.create.call_args.kwargs["messages"]
        feedback = repair_messages[-1]["content"]

        self.assertEqual(
            repair_messages[-1]["role"],
            "user",
        )
        self.assertIn(
            "Allowed citation labels: [S1]",
            feedback,
        )
        self.assertIn(
            "previous answer is not evidence",
            feedback,
        )

    def test_invalid_repair_is_rejected_after_two_calls(self):
        rejected = "The incident owner approves rollback. [S99]"

        self.create.side_effect = [
            make_completion(
                "The incident owner approves rollback."
            ),
            make_completion(rejected),
        ]

        with self.assertRaises(GenerationError) as caught:
            generate_answer(
                "Who approves a rollback?",
                self.context,
            )

        self.assertEqual(self.create.call_count, 2)
        self.assertEqual(
            caught.exception.rejected_answer,
            rejected,
        )

    def test_incomplete_generation_is_not_retried(self):
        self.create.return_value = make_completion(
            "The incident owner",
            finish_reason="length",
        )

        with self.assertRaises(GenerationError):
            generate_answer(
                "Who approves a rollback?",
                self.context,
            )

        self.create.assert_called_once()

    def test_abstention_is_returned_without_repair(self):
        self.create.return_value = make_completion(
            INSUFFICIENT_EVIDENCE
        )

        answer = generate_answer(
            "What is the incident owner's salary?",
            self.context,
        )

        self.assertEqual(answer, INSUFFICIENT_EVIDENCE)
        self.create.assert_called_once()

    def test_empty_context_skips_provider(self):
        empty_context = PreparedContext(
            sources=(),
            omitted_chunks=0,
        )

        answer = generate_answer(
            "Who approves a rollback?",
            empty_context,
        )

        self.assertEqual(answer, INSUFFICIENT_EVIDENCE)
        self.groq_constructor.assert_not_called()

    def test_trace_records_first_attempt_success(self):
        self.create.return_value = make_completion(
            "The incident owner approves rollback. [S1]"
        )
        trace = GenerationTrace()

        generate_answer(
            "Who approves a rollback?",
            self.context,
            trace=trace,
        )

        self.assertEqual(trace.attempts, 1)
        self.assertEqual(trace.citation_failures, 0)
        self.assertFalse(trace.repair_attempted)

    def test_trace_records_successful_repair(self):
        self.create.side_effect = [
            make_completion(
                "The incident owner approves rollback."
            ),
            make_completion(
                "The incident owner approves rollback. [S1]"
            ),
        ]
        trace = GenerationTrace()

        generate_answer(
            "Who approves a rollback?",
            self.context,
            trace=trace,
        )

        self.assertEqual(trace.attempts, 2)
        self.assertEqual(trace.citation_failures, 1)
        self.assertTrue(trace.repair_attempted)

    def test_trace_survives_failed_repair(self):
        self.create.side_effect = [
            make_completion("Approval is required."),
            make_completion("Approval is required. [S99]"),
        ]
        trace = GenerationTrace()

        with self.assertRaises(GenerationError):
            generate_answer(
                "Who approves a rollback?",
                self.context,
                trace=trace,
            )

        self.assertEqual(trace.attempts, 2)
        self.assertEqual(trace.citation_failures, 2)
        self.assertTrue(trace.repair_attempted)

    def test_spaced_citations_are_normalized_without_retry(self):
        variants = [
            "[ S1 ]",
            "[S1 ]",
            "[ S1]",
            "\u3010 S1 \u3011",
        ]

        for citation in variants:
            with self.subTest(citation=citation):
                self.create.reset_mock()
                self.create.return_value = make_completion(
                    f"The incident owner approves rollback. {citation}"
                )
                trace = GenerationTrace()

                answer = generate_answer(
                    "Who approves a rollback?",
                    self.context,
                    trace=trace,
                )

                self.assertEqual(
                    answer,
                    "The incident owner approves rollback. [S1]",
                )
                self.create.assert_called_once()
                self.assertEqual(trace.attempts, 1)
                self.assertEqual(trace.citation_failures, 0)

    def test_unknown_spaced_citations_remain_invalid(self):
        self.create.side_effect = [
            make_completion(
                "The incident owner approves rollback. [ S99 ]"
            ),
            make_completion(
                "The incident owner approves rollback. [ S99 ]"
            ),
        ]
        trace = GenerationTrace()

        with self.assertRaises(GenerationError):
            generate_answer(
                "Who approves a rollback?",
                self.context,
                trace=trace,
            )

        self.assertEqual(trace.attempts, 2)
        self.assertEqual(trace.citation_failures, 2)


if __name__ == "__main__":
    unittest.main()