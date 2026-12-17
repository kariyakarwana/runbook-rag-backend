import json
import re
from hashlib import sha256

from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk, Document


CHUNKER_VERSION = "word-window-v1"


def chunk_document(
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

    word_matches = list(re.finditer(r"\S+", document.content))

    if not word_matches:
        raise ValueError("Document content must contain at least one word")

    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for start_word in range(0, len(word_matches), step):
        end_word = min(start_word + chunk_size, len(word_matches))

        start_char = word_matches[start_word].start()
        end_char = word_matches[end_word - 1].end()

        content = document.content[start_char:end_char]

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

        chunk_id = sha256(identity.encode("utf-8")).hexdigest()

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                source=document.source,
                title=document.title,
                document_hash=document.content_hash,
                chunk_index=len(chunks),
                start_word=start_word,
                end_word=end_word,
                content=content,
            )
        )

        if end_word == len(word_matches):
            break

    return chunks


def main() -> None:
    documents = load_documents()

    for document in documents:
        chunks = chunk_document(document)

        print(f"\n{document.source}: {len(chunks)} chunks")

        for chunk in chunks:
            print(
                f"\nChunk {chunk.chunk_index} "
                f"| words [{chunk.start_word}, {chunk.end_word}) "
                f"| ID {chunk.chunk_id[:12]}..."
            )
            print(chunk.content)
            print("-" * 60)


if __name__ == "__main__":
    main()