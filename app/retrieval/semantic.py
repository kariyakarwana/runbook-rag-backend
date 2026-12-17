import argparse
import json
import logging
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from sentence_transformers import SentenceTransformer

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk
from app.retrieval.embedding_cache import (
    build_manifest,
    load_embeddings,
    save_embeddings,
)
from app.retrieval.keyword import KeywordRetriever


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SemanticResult:
    chunk: Chunk
    score: float


class SemanticRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        cache_dir: Path | None = None,
        model_revision: str = MODEL_REVISION,
    ) -> None:
        if not chunks:
            raise ValueError("At least one chunk is required")

        self._chunks = tuple(chunks)
        self.cache_status = "disabled"

        self._model = SentenceTransformer(
            MODEL_NAME,
            revision=model_revision,
            device="cpu",
        )

        # Check lengths even when cached embeddings may be available.
        for chunk in self._chunks:
            self._validate_length(
                chunk.content,
                chunk.chunk_id,
            )

        manifest = None

        if cache_dir is not None:
            cache_dir = Path(cache_dir)

            dimensions = self._model.get_embedding_dimension()

            if not isinstance(dimensions, int) or dimensions <= 0:
                raise ValueError(
                    "The embedding model must report a positive "
                    "integer embedding dimension."
                )

            # Update the recipe version if encoding behavior changes.
            encoder_version = json.dumps(
                {
                    "recipe": "normalized-document-encode-v1",
                    "device": "cpu",
                    "batch_size": 16,
                    "max_seq_length": self._model.max_seq_length,
                    "packages": {
                        package: version(package)
                        for package in (
                            "sentence-transformers",
                            "transformers",
                            "tokenizers",
                            "torch",
                            "numpy",
                        )
                    },
                },
                sort_keys=True,
            )

            manifest = build_manifest(
                list(self._chunks),
                model_name=MODEL_NAME,
                model_revision=model_revision,
                dimensions=dimensions,
                encoder_version=encoder_version,
            )

            self.cache_status = "miss"

            try:
                cached = load_embeddings(
                    cache_dir,
                    manifest,
                )
            except (
                OSError,
                ValueError,
                KeyError,
                EOFError,
                BadZipFile,
            ) as exc:
                logger.warning(
                    "Embedding cache could not be loaded; "
                    "rebuilding (%s).",
                    type(exc).__name__,
                )
                cached = None
                self.cache_status = "rebuilt"

            if cached is not None:
                self._embeddings = cached
                self.cache_status = "hit"
                return

        # Encode documents only when caching is disabled,
        # the cache is missing, or the cached data is invalid.
        texts = [
            chunk.content
            for chunk in self._chunks
        ]

        self._embeddings = np.asarray(
            self._model.encode(
                texts,
                batch_size=16,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        if cache_dir is not None and manifest is not None:
            save_embeddings(
                cache_dir,
                manifest,
                self._embeddings,
            )

    def _validate_length(
        self,
        text: str,
        label: str,
    ) -> None:
        token_ids = self._model.tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
        )

        if len(token_ids) > self._model.max_seq_length:
            raise ValueError(
                f"{label} contains {len(token_ids)} model tokens, "
                f"exceeding the limit of "
                f"{self._model.max_seq_length}"
            )

    @property
    def embedding_shape(self) -> tuple[int, int]:
        rows, columns = self._embeddings.shape
        return int(rows), int(columns)

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[SemanticResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query = query.strip()

        if not query:
            return []

        self._validate_length(query, "Query")

        # Queries still need encoding, even after a document-cache hit.
        query_embedding = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        # For normalized vectors, the dot product equals cosine similarity.
        scores = self._embeddings @ query_embedding

        ranked_indices = sorted(
            range(len(self._chunks)),
            key=lambda index: (
                -float(scores[index]),
                self._chunks[index].source,
                self._chunks[index].chunk_index,
                self._chunks[index].chunk_id,
            ),
        )

        return [
            SemanticResult(
                chunk=self._chunks[index],
                score=float(
                    np.clip(scores[index], -1.0, 1.0)
                ),
            )
            for index in ranked_indices[:top_k]
        ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare keyword and semantic retrieval."
    )
    parser.add_argument("query")
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")

    chunks: list[Chunk] = []

    # This standalone comparison retains the original word-window baseline.
    # The API selects its chunker separately in app/main.py.
    for document in load_documents():
        chunks.extend(chunk_document(document))

    print(f"Loading embedding model: {MODEL_NAME}")

    semantic = SemanticRetriever(chunks)
    keyword = KeywordRetriever(chunks)

    print(f"Embedding matrix shape: {semantic.embedding_shape}")
    print(f"Query: {args.query}")

    comparisons = [
        (
            "Keyword coverage",
            keyword.search(
                args.query,
                top_k=args.top_k,
            ),
        ),
        (
            "Semantic cosine similarity",
            semantic.search(
                args.query,
                top_k=args.top_k,
            ),
        ),
    ]

    for method, results in comparisons:
        print(f"\n=== {method} ===")

        if not results:
            print("No results.")
            continue

        for rank, result in enumerate(results, start=1):
            print(
                f"\n{rank}. {result.chunk.source} "
                f"| chunk {result.chunk.chunk_index} "
                f"| score {result.score:.3f}"
            )
            print(result.chunk.content)


if __name__ == "__main__":
    main()