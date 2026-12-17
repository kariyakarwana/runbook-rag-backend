import re
import unittest
from hashlib import sha256

from app.ingestion.models import Document
from app.ingestion.section_chunker import chunk_document_by_section


def make_document(content: str) -> Document:
    return Document(
        source="example.md",
        title="Example",
        content=content,
        content_hash=sha256(
            content.encode("utf-8")
        ).hexdigest(),
    )


class SectionChunkerTests(unittest.TestCase):
    def test_short_sections_do_not_mix(self):
        document = make_document(
            "# Runbook\nIntroduction.\n\n"
            "## Rollback\nRestore the previous image.\n"
            "Do not automatically reverse database migrations.\n\n"
            "## Communication\nPublish an update."
        )

        chunks = chunk_document_by_section(document)

        self.assertEqual(len(chunks), 3)
        self.assertIn("## Rollback", chunks[1].content)
        self.assertIn(
            "Do not automatically reverse database migrations.",
            chunks[1].content,
        )
        self.assertNotIn(
            "## Communication",
            chunks[1].content,
        )

    def test_offsets_map_to_original_document(self):
        document = make_document(
            "# Guide\nIntro text.\n\n"
            "## First\nOne two three four five six seven eight.\n\n"
            "## Second\nNine ten eleven."
        )
        original_words = re.findall(r"\S+", document.content)

        chunks = chunk_document_by_section(
            document,
            chunk_size=6,
            overlap=2,
        )

        covered_positions = set()

        for index, chunk in enumerate(chunks):
            self.assertEqual(chunk.chunk_index, index)

            self.assertEqual(
                re.findall(r"\S+", chunk.content),
                original_words[chunk.start_word:chunk.end_word],
            )

            self.assertLessEqual(
                chunk.end_word - chunk.start_word,
                6,
            )

            covered_positions.update(
                range(chunk.start_word, chunk.end_word)
            )

        self.assertEqual(
            covered_positions,
            set(range(len(original_words))),
        )

    def test_repeated_sections_have_distinct_stable_ids(self):
        document = make_document(
            "## Same\nRepeated content.\n\n"
            "## Same\nRepeated content."
        )

        first = chunk_document_by_section(document)
        second = chunk_document_by_section(document)

        self.assertEqual(
            [chunk.chunk_id for chunk in first],
            [chunk.chunk_id for chunk in second],
        )

        self.assertEqual(
            len({chunk.chunk_id for chunk in first}),
            len(first),
        )

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document_by_section(make_document("   "))

        for chunk_size, overlap in [(0, 0), (5, -1), (5, 5)]:
            with self.subTest(
                chunk_size=chunk_size,
                overlap=overlap,
            ):
                with self.assertRaises(ValueError):
                    chunk_document_by_section(
                        make_document("Some content."),
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )


if __name__ == "__main__":
    unittest.main()