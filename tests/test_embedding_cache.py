import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document
from app.retrieval.embedding_cache import (
    build_manifest,
    cache_path,
    load_embeddings,
    save_embeddings,
)


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.directory = Path(directory)

        content = "Check whether the access token has expired."

        document = Document(
            source="authentication.md",
            title="Authentication",
            content=content,
            content_hash=sha256(
                content.encode("utf-8")
            ).hexdigest(),
        )

        self.chunks = chunk_document(document)
        self.manifest = self.make_manifest(self.chunks)

        # Two dimensions keep this storage test small.
        # The real embedding model uses its actual output dimensions.
        self.embeddings = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

    def make_manifest(self, chunks, revision="test-revision-a"):
        return build_manifest(
            chunks,
            model_name="test-model",
            model_revision=revision,
            dimensions=2,
            encoder_version="test-encoder-v1",
        )

    def test_missing_cache_returns_none(self):
        self.assertIsNone(
            load_embeddings(self.directory, self.manifest)
        )

    def test_saved_embeddings_round_trip(self):
        save_embeddings(
            self.directory,
            self.manifest,
            self.embeddings,
        )

        loaded = load_embeddings(
            self.directory,
            self.manifest,
        )

        np.testing.assert_array_equal(loaded, self.embeddings)

    def test_content_and_model_changes_invalidate_cache(self):
        save_embeddings(
            self.directory,
            self.manifest,
            self.embeddings,
        )

        changed_chunks = [
            replace(
                self.chunks[0],
                content="Verify the token issuer.",
            )
        ]

        changed_manifests = [
            self.make_manifest(changed_chunks),
            self.make_manifest(
                self.chunks,
                revision="test-revision-b",
            ),
        ]

        for manifest in changed_manifests:
            with self.subTest(manifest=manifest):
                self.assertIsNone(
                    load_embeddings(self.directory, manifest)
                )

    def test_chunk_order_changes_cache_identity(self):
        second_chunk = replace(
            self.chunks[0],
            chunk_id="second-chunk",
            chunk_index=1,
            content="Verify the token issuer.",
        )

        forward = self.make_manifest(
            [self.chunks[0], second_chunk]
        )
        reversed_order = self.make_manifest(
            [second_chunk, self.chunks[0]]
        )

        self.assertNotEqual(
            cache_path(self.directory, forward),
            cache_path(self.directory, reversed_order),
        )

    def test_invalid_vectors_are_rejected(self):
        invalid_arrays = [
            np.array([[1.0]], dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float64),
            np.array([[np.nan, 0.0]], dtype=np.float32),
            np.array([[0.0, 0.0]], dtype=np.float32),
            np.array([[2.0, 0.0]], dtype=np.float32),
        ]

        for embeddings in invalid_arrays:
            with self.subTest(embeddings=embeddings):
                with self.assertRaises(ValueError):
                    save_embeddings(
                        self.directory,
                        self.manifest,
                        embeddings,
                    )


if __name__ == "__main__":
    unittest.main()