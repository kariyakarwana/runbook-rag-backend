import unittest
from hashlib import sha256

from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document
from app.retrieval.keyword import KeywordRetriever, tokenize


def make_retriever() -> KeywordRetriever:
    texts = {
        "authentication.md": "Check expired access token.",
        "deployment.md": "Deployment rollback restores the previous image.",
    }

    chunks = []

    for source, content in texts.items():
        document = Document(
            source=source,
            title=source,
            content=content,
            content_hash=sha256(content.encode("utf-8")).hexdigest(),
        )
        chunks.extend(chunk_document(document))

    return KeywordRetriever(chunks)


class KeywordRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = make_retriever()

    def test_tokenizer_normalizes_and_deduplicates(self):
        self.assertEqual(
            tokenize("The TOKEN, token! HTTP 401"),
            {"token", "http", "401"},
        )

    def test_retrieves_expected_source(self):
        results = self.retriever.search("expired token")

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].chunk.source,
            "authentication.md",
        )
        self.assertEqual(results[0].score, 1.0)
        self.assertEqual(
            results[0].matched_terms,
            ("expired", "token"),
        )

    def test_ranks_more_query_coverage_first(self):
        results = self.retriever.search("token deployment rollback")

        self.assertEqual(
            results[0].chunk.source,
            "deployment.md",
        )
        self.assertAlmostEqual(results[0].score, 2 / 3)
        self.assertAlmostEqual(results[1].score, 1 / 3)

    def test_unmatched_or_empty_queries_return_no_results(self):
        for query in ["penguin telescope", "", "the is"]:
            with self.subTest(query=query):
                self.assertEqual(self.retriever.search(query), [])

    def test_top_k_limits_results(self):
        results = self.retriever.search("token rollback", top_k=1)

        self.assertEqual(len(results), 1)

    def test_invalid_top_k_is_rejected(self):
        for top_k in [0, -1]:
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    self.retriever.search("token", top_k=top_k)


if __name__ == "__main__":
    unittest.main()