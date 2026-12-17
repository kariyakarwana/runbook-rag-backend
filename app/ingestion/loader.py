from hashlib import sha256
from pathlib import Path

from app.ingestion.models import Document


BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCUMENTS_DIR = BACKEND_ROOT / "data" / "documents"


def extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        stripped_line = line.strip()

        if stripped_line.startswith("# "):
            title = stripped_line[2:].strip()

            if title:
                return title

    return fallback


def load_documents(
    directory: Path = DEFAULT_DOCUMENTS_DIR,
) -> list[Document]:
    directory = directory.resolve()

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Document directory does not exist: {directory}"
        )

    paths = sorted(directory.rglob("*.md"))

    if not paths:
        raise ValueError(
            f"No Markdown documents found in: {directory}"
        )

    documents: list[Document] = []

    for path in paths:
        content = path.read_text(encoding="utf-8").strip()

        if not content:
            raise ValueError(f"Document is empty: {path.name}")

        source = path.relative_to(directory).as_posix()
        title = extract_title(content, fallback=path.stem)
        content_hash = sha256(content.encode("utf-8")).hexdigest()

        document = Document(
            source=source,
            title=title,
            content=content,
            content_hash=content_hash,
        )

        documents.append(document)

    return documents


def main() -> None:
    documents = load_documents()

    print(f"Loaded {len(documents)} documents\n")

    for document in documents:
        print(f"Source: {document.source}")
        print(f"Title: {document.title}")
        print(f"Characters: {len(document.content)}")
        print(f"Content hash: {document.content_hash[:12]}...")
        print()


if __name__ == "__main__":
    main()