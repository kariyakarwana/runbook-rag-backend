from dataclasses import dataclass

@dataclass(frozen=True)
class Document:
    source: str
    title: str
    content: str
    content_hash: str

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    title: str
    document_hash: str
    chunk_index: int
    start_word: int
    end_word: int
    content: str

Document(
    source="deployment.md",
    title="Deployment Runbook",
    content="Document text...",
    content_hash="...",
)