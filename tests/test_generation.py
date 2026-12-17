import unittest

from app.generation.context import ContextSource, PreparedContext
from app.generation.groq_client import (
    GenerationError,
    INSUFFICIENT_EVIDENCE,
    validate_citation_labels,
)


class CitationValidationTests(unittest.TestCase):
    def setUp(self):
        self.context = PreparedContext(
            sources=(
                ContextSource(
                    label="S1",
                    chunk_id="test-chunk",
                    source="incidents.md",
                    title="Incident Response",
                    content="The incident owner must approve the rollback.",
                ),
            ),
            omitted_chunks=0,
        )

    def test_supplied_label_is_accepted(self):
        validate_citation_labels(
            "The incident owner must approve the rollback. [S1]",
            self.context,
        )

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(GenerationError):
            validate_citation_labels(
                "The incident owner approves it. [S9]",
                self.context,
            )

    def test_answer_without_citations_is_rejected(self):
        with self.assertRaises(GenerationError):
            validate_citation_labels(
                "The incident owner approves it.",
                self.context,
            )

    def test_exact_insufficient_evidence_response_is_accepted(self):
        validate_citation_labels(
            INSUFFICIENT_EVIDENCE,
            self.context,
        )


if __name__ == "__main__":
    unittest.main()