import unittest
from hashlib import sha256

from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document


def make_document(content: str) -> Document:
    return Document(
        source="example.md",
        title="Example",
        content=content,
        content_hash=sha256(content.encode("utf-8")).hexdigest(),
    )


class ChunkerTests(unittest.TestCase):
    def test_overlap_and_final_word_are_preserved(self):
        document = make_document("zero one two three four five six")

        chunks = chunk_document(document, chunk_size=4, overlap=1)

        self.assertEqual(
            [chunk.content for chunk in chunks],
            ["zero one two three", "three four five six"],
        )
        self.assertEqual(
            [(chunk.start_word, chunk.end_word) for chunk in chunks],
            [(0, 4), (3, 7)],
        )
        self.assertTrue(
            all(chunk.source == "example.md" for chunk in chunks)
        )

    def test_short_document_preserves_line_breaks(self):
        document = make_document("# Title\n\nShort paragraph.")

        chunks = chunk_document(document, chunk_size=10, overlap=2)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content, document.content)

    def test_invalid_settings_are_rejected(self):
        document = make_document("some example text")

        for size, overlap in [(0, 0), (4, -1), (4, 4), (4, 5)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_document(document, size, overlap)

    def test_ids_are_repeatable_and_change_with_content(self):
        original = make_document("one two three")
        updated = make_document("one two changed")

        first = chunk_document(original)[0]
        repeated = chunk_document(original)[0]
        changed = chunk_document(updated)[0]

        self.assertEqual(first.chunk_id, repeated.chunk_id)
        self.assertNotEqual(first.chunk_id, changed.chunk_id)

    def test_empty_content_is_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document(make_document(" \n "))


if __name__ == "__main__":
    unittest.main()