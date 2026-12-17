import unittest
from hashlib import sha256
from unittest.mock import Mock, patch

import numpy as np

from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document
from app.retrieval.semantic import SemanticRetriever

from pathlib import Path
from tempfile import TemporaryDirectory


def make_chunks():
    examples = [
        ("deployment.md", "Restore the previous release."),
        ("authentication.md", "Check the expired access token."),
    ]

    chunks = []

    for source, content in examples:
        document = Document(
            source=source,
            title=source,
            content=content,
            content_hash=sha256(content.encode("utf-8")).hexdigest(),
        )
        chunks.extend(chunk_document(document))

    return chunks


class SemanticRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.chunks = make_chunks()

        self.model = Mock()
        self.model.max_seq_length = 256

        self.model.tokenizer.encode.side_effect = (
            lambda text, **kwargs: list(range(len(text.split()) + 2))
        )

        self.model.encode.return_value = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )

        model_patch = patch(
            "app.retrieval.semantic.SentenceTransformer",
            return_value=self.model,
        )
        model_patch.start()
        self.addCleanup(model_patch.stop)

        self.retriever = SemanticRetriever(self.chunks)

    def test_ranking_preserves_source_mapping(self):
        self.model.encode.return_value = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

        results = self.retriever.search("restore a release")

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk.source, "deployment.md")
        self.assertEqual(results[1].chunk.source, "authentication.md")
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[1].score, 0.0)

    def test_top_k_limits_results(self):
        self.model.encode.return_value = np.array(
            [[0.0, 1.0]],
            dtype=np.float32,
        )

        results = self.retriever.search("expired token", top_k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.source, "authentication.md")

    def test_blank_query_does_not_call_encoder(self):
        self.model.encode.reset_mock()

        results = self.retriever.search("   ")

        self.assertEqual(results, [])
        self.model.encode.assert_not_called()

    def test_invalid_top_k_is_rejected(self):
        for top_k in [0, -1]:
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    self.retriever.search("rollback", top_k=top_k)

    def test_oversized_query_is_rejected_before_encoding(self):
        self.model.tokenizer.encode.return_value = [1] * 257
        self.model.tokenizer.encode.side_effect = None
        self.model.encode.reset_mock()

        with self.assertRaisesRegex(ValueError, "exceeding the limit"):
            self.retriever.search("oversized query")

        self.model.encode.assert_not_called()

    def test_oversized_chunk_is_rejected_before_encoding(self):
        self.model.tokenizer.encode.return_value = [1] * 257
        self.model.tokenizer.encode.side_effect = None
        self.model.encode.reset_mock()

        with self.assertRaisesRegex(ValueError, "exceeding the limit"):
            SemanticRetriever(self.chunks)

        self.model.encode.assert_not_called()

    def test_searches_do_not_reembed_documents(self):
        self.model.encode.reset_mock()
        self.model.encode.return_value = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

        self.retriever.search("rollback")
        self.retriever.search("previous release")

        self.assertEqual(self.model.encode.call_count, 2)

        encoded_inputs = [
            call.args[0]
            for call in self.model.encode.call_args_list
        ]

        self.assertEqual(
            encoded_inputs,
            [["rollback"], ["previous release"]],
        )

    def test_empty_collection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "At least one chunk"):
            SemanticRetriever([])

    def test_second_instance_reuses_cached_document_embeddings(self):
        self.model.get_embedding_dimension.return_value = 2

        with TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            self.model.encode.reset_mock()

            first = SemanticRetriever(
                self.chunks,
                cache_dir=cache_dir,
            )

            self.assertEqual(first.cache_status, "miss")
            self.model.encode.assert_called_once()

            self.model.encode.reset_mock()

            second = SemanticRetriever(
                self.chunks,
                cache_dir=cache_dir,
            )

            self.assertEqual(second.cache_status, "hit")
            self.model.encode.assert_not_called()

            # Queries must still be embedded after a cache hit.
            self.model.encode.return_value = np.array(
                [[1.0, 0.0]],
                dtype=np.float32,
            )

            results = second.search("restore a release")

            self.model.encode.assert_called_once()
            self.assertEqual(
                self.model.encode.call_args.args[0],
                ["restore a release"],
            )
            self.assertEqual(
                results[0].chunk.source,
                "deployment.md",
            )

    def test_corrupted_cache_is_rebuilt(self):
        self.model.get_embedding_dimension.return_value = 2

        with TemporaryDirectory() as directory:
            cache_dir = Path(directory)

            SemanticRetriever(
                self.chunks,
                cache_dir=cache_dir,
            )

            cache_file = next(cache_dir.glob("*.npz"))
            cache_file.write_bytes(b"invalid cache contents")

            self.model.encode.reset_mock()

            rebuilt = SemanticRetriever(
                self.chunks,
                cache_dir=cache_dir,
            )

            self.assertEqual(rebuilt.cache_status, "rebuilt")
            self.model.encode.assert_called_once()

            self.model.encode.reset_mock()

            loaded = SemanticRetriever(
                self.chunks,
                cache_dir=cache_dir,
            )

            self.assertEqual(loaded.cache_status, "hit")
            self.model.encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()