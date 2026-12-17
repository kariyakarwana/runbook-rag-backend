import unittest
from hashlib import sha256
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.ingestion.models import Document
from app.main import app
from app.ingestion.chunker import chunk_document
from app.retrieval.semantic import SemanticResult


class SearchAPITests(unittest.TestCase):
    def setUp(self):
        content = "Check whether the access token has expired."

        document = Document(
            source="authentication.md",
            title="Authentication",
            content=content,
            content_hash=sha256(content.encode("utf-8")).hexdigest(),
        )

        loader_patch = patch(
            "app.main.load_documents",
            return_value=[document],
        )
        self.loader = loader_patch.start()
        self.addCleanup(loader_patch.stop)

        semantic_patch = patch("app.main.SemanticRetriever")
        semantic_constructor = semantic_patch.start()
        self.addCleanup(semantic_patch.stop)

        self.semantic = semantic_constructor.return_value
        self.semantic.search.return_value = [
            SemanticResult(
                chunk=chunk_document(document)[0],
                score=0.42,
            )
        ]

        self.client = self.enterContext(TestClient(app))

    def test_semantic_method_routes_to_semantic_retriever(self):
        response = self.client.post(
            "/search",
            json={
                "query": "restore an earlier release",
                "top_k": 2,
                "method": "semantic",
            },
        )

        self.assertEqual(response.status_code, 200)

        body = response.json()

        self.assertEqual(body["retrieval_method"], "semantic-cosine")
        self.assertEqual(len(body["results"]), 1)
        self.assertAlmostEqual(body["results"][0]["score"], 0.42)
        self.assertEqual(body["results"][0]["matched_terms"], [])

        self.semantic.search.assert_called_once_with(
            query="restore an earlier release",
            top_k=2,
        )

    def test_semantic_negative_score_is_preserved(self):
        existing_result = self.semantic.search.return_value[0]

        self.semantic.search.return_value = [
            SemanticResult(
                chunk=existing_result.chunk,
                score=-0.026,
            )
        ]

        response = self.client.post(
            "/search",
            json={
                "query": "penguins",
                "method": "semantic",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(
            response.json()["results"][0]["score"],
            -0.026,
        )

    def test_semantic_length_error_returns_422(self):
        self.semantic.search.side_effect = ValueError(
            "Query exceeds the model token limit"
        )

        response = self.client.post(
            "/search",
            json={
                "query": "example query",
                "method": "semantic",
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"],
            "Query exceeds the model token limit",
        )

    def test_search_returns_evidence(self):
        response = self.client.post(
            "/search",
            json={"query": "  expired token  ", "top_k": 1},
        )

        self.assertEqual(response.status_code, 200)
        self.semantic.search.assert_not_called()

        body = response.json()

        self.assertEqual(body["query"], "expired token")
        self.assertEqual(body["retrieval_method"], "keyword-coverage")
        self.assertEqual(len(body["results"]), 1)

        hit = body["results"][0]

        self.assertEqual(hit["source"], "authentication.md")
        self.assertEqual(hit["score"], 1.0)
        self.assertIn("access token", hit["content"])
        self.assertEqual(hit["matched_terms"], ["expired", "token"])

    def test_no_matches_returns_empty_results(self):
        response = self.client.post(
            "/search",
            json={"query": "penguin telescope"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])

    def test_invalid_requests_are_rejected(self):
        invalid_bodies = [
            {},
            {"query": ""},
            {"query": "   "},
            {"query": "x" * 1001},
            {"query": "token", "top_k": 0},
            {"query": "token", "top_k": 11},
            {"query": "token", "top_k": "3"},
            {"query": "token", "top_k": True},
            {"query": "token", "unexpected": "value"},
            {"query": "token", "method": "unknown"},
        ]

        for body in invalid_bodies:
            with self.subTest(body=body):
                response = self.client.post("/search", json=body)
                self.assertEqual(response.status_code, 422)

    def test_documents_are_loaded_once_per_startup(self):
        for _ in range(2):
            response = self.client.post(
                "/search",
                json={"query": "token"},
            )
            self.assertEqual(response.status_code, 200)

        self.loader.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()