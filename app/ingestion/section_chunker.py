import json
import re
from hashlib import sha256

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk, Document


CHUNKER_VERSION = "markdown-sections-v1"

# Supported format: Markdown headings starting at the beginning of a line.
HEADING_PATTERN = re.compile(r"^#{1,6}[ \t]+\S.*$", re.MULTILINE)


def chunk_document_by_section(
    document: Document,
    chunk_size: int = 60,
    overlap: int = 15,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be greater than or equal to zero "
            "and smaller than chunk_size"
        )

    if not document.content.strip():
        raise ValueError("Document content must contain at least one word")

    # Each heading starts a new section.
    # Preserve any introductory content before the first heading.
    boundaries = sorted(
        {
            0,
            len(document.content),
            *(
                match.start()
                for match in HEADING_PATTERN.finditer(document.content)
            ),
        }
    )

    chunks: list[Chunk] = []
    word_offset = 0

    for start_char, end_char in zip(boundaries, boundaries[1:]):
        section_text = document.content[start_char:end_char]
        section_word_count = len(re.findall(r"\S+", section_text))

        if section_word_count == 0:
            continue

        section_document = Document(
            source=document.source,
            title=document.title,
            content=section_text,
            content_hash=sha256(
                section_text.encode("utf-8")
            ).hexdigest(),
        )

        # Short sections stay whole.
        # Long sections use the existing bounded word-window fallback.
        section_chunks = chunk_document(
            section_document,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for section_chunk in section_chunks:
            start_word = word_offset + section_chunk.start_word
            end_word = word_offset + section_chunk.end_word

            identity = json.dumps(
                [
                    CHUNKER_VERSION,
                    document.source,
                    document.content_hash,
                    chunk_size,
                    overlap,
                    start_word,
                    end_word,
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )

            chunks.append(
                Chunk(
                    chunk_id=sha256(
                        identity.encode("utf-8")
                    ).hexdigest(),
                    source=document.source,
                    title=document.title,
                    document_hash=document.content_hash,
                    chunk_index=len(chunks),
                    start_word=start_word,
                    end_word=end_word,
                    content=section_chunk.content,
                )
            )

        word_offset += section_word_count

    return chunks


def main() -> None:
    for document in load_documents():
        baseline = chunk_document(document)
        section_chunks = chunk_document_by_section(document)

        print(f"\n{document.source}")
        print(
            f"Word-window chunks: {len(baseline)} | "
            f"Section-aware chunks: {len(section_chunks)}"
        )

        for chunk in section_chunks:
            print(
                f"\nChunk {chunk.chunk_index} "
                f"| words [{chunk.start_word}, {chunk.end_word})"
            )
            print(chunk.content)
            print("-" * 60)


if __name__ == "__main__":
    main()