import json
import unittest
from hashlib import sha256

from app.generation.context import build_messages, prepare_context
from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document


def make_chunk(source: str, content: str):
    document = Document(
        source=source,
        title=source,
        content=content,
        content_hash=sha256(content.encode("utf-8")).hexdigest(),
    )
    return chunk_document(document)[0]


class ContextTests(unittest.TestCase):
    def test_labels_preserve_source_mapping_and_remove_duplicates(self):
        first = make_chunk("first.md", "First passage.")
        second = make_chunk("second.md", "Second passage.")

        context = prepare_context([first, first, second])

        self.assertEqual(
            [source.label for source in context.sources],
            ["S1", "S2"],
        )
        self.assertEqual(context.sources[0].chunk_id, first.chunk_id)
        self.assertEqual(context.sources[1].source, "second.md")

    def test_budget_skips_whole_passages(self):
        first = make_chunk("first.md", "12345")
        second = make_chunk("second.md", "67890")

        context = prepare_context(
            [first, second],
            max_characters=5,
        )

        self.assertEqual(len(context.sources), 1)
        self.assertEqual(context.sources[0].content, "12345")
        self.assertEqual(context.omitted_chunks, 1)

    def test_messages_preserve_question_and_evidence(self):
        chunk = make_chunk("guide.md", "Use the previous healthy image.")
        context = prepare_context([chunk])

        messages = build_messages("  How do I roll back?  ", context)
        payload = json.loads(messages[1]["content"])

        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(payload["question"], "How do I roll back?")
        self.assertEqual(payload["evidence"][0]["label"], "S1")
        self.assertEqual(payload["evidence"][0]["content"], chunk.content)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare_context([], max_characters=0)

        with self.assertRaises(ValueError):
            build_messages("   ", prepare_context([]))


if __name__ == "__main__":
    unittest.main()