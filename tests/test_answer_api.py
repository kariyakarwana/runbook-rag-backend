import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.generation.groq_client import GenerationError
from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document
from app.main import app


class AnswerAPITests(unittest.TestCase):
    def setUp(self):
        content = (
            "The incident owner must approve a production rollback."
        )

        document = Document(
            source="incidents.md",
            title="Incident Response Guide",
            content=content,
            content_hash=sha256(
                content.encode("utf-8")
            ).hexdigest(),
        )

        self.chunk = chunk_document(document)[0]

        self.enterContext(
            patch(
                "app.main.load_documents",
                return_value=[document],
            )
        )

        # Prevent model loading during API tests.
        self.enterContext(
            patch("app.main.SemanticRetriever")
        )

        hybrid_constructor = self.enterContext(
            patch("app.main.HybridRetriever")
        )
        self.retriever = hybrid_constructor.return_value
        self.retriever.search.return_value = [
            SimpleNamespace(chunk=self.chunk, score=0.03)
        ]

        # Prevent real provider requests during API tests.
        self.generator = self.enterContext(
            patch(
                "app.main.generate_answer",
                return_value=(
                    "The incident owner must approve "
                    "a production rollback [S1]."
                ),
            )
        )

        self.client = self.enterContext(TestClient(app))

    def test_answer_preserves_supplied_evidence(self):
        response = self.client.post(
            "/answer",
            json={"question": "  Who approves a rollback?  "},
        )

        self.assertEqual(response.status_code, 200)

        body = response.json()
        self.assertEqual(
            body["question"],
            "Who approves a rollback?",
        )
        self.assertEqual(
            body["retrieval_method"],
            "hybrid-rrf",
        )
        self.assertIn("[S1]", body["answer"])
        self.assertEqual(body["omitted_chunks"], 0)
        self.assertEqual(len(body["sources"]), 1)

        source = body["sources"][0]
        self.assertEqual(source["label"], "S1")
        self.assertEqual(source["chunk_id"], self.chunk.chunk_id)
        self.assertEqual(source["content"], self.chunk.content)

        self.retriever.search.assert_called_once_with(
            "Who approves a rollback?",
            top_k=3,
        )

        self.generator.assert_called_once()
        question, context = self.generator.call_args.args

        self.assertEqual(question, body["question"])
        self.assertEqual(
            context.sources[0].chunk_id,
            source["chunk_id"],
        )

    def test_invalid_requests_do_not_generate(self):
        invalid_bodies = [
            {},
            {"question": ""},
            {"question": "   "},
            {"question": "x" * 1001},
            {"question": "Rollback?", "unexpected": True},
        ]

        for body in invalid_bodies:
            with self.subTest(body=body):
                response = self.client.post(
                    "/answer",
                    json=body,
                )
                self.assertEqual(response.status_code, 422)

        self.generator.assert_not_called()
        self.retriever.search.assert_not_called()

    def test_retrieval_length_error_returns_422(self):
        self.retriever.search.side_effect = ValueError(
            "Query exceeds the model token limit"
        )

        response = self.client.post(
            "/answer",
            json={"question": "Who approves a rollback?"},
        )

        self.assertEqual(response.status_code, 422)
        self.generator.assert_not_called()

    def test_generation_failure_returns_generic_502(self):
        self.generator.side_effect = GenerationError(
            "Internal provider diagnostic"
        )

        response = self.client.post(
            "/answer",
            json={"question": "Who approves a rollback?"},
        )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "Could not produce a validated answer. "
            "Please try again later.",
        )
        self.assertNotIn(
            "Internal provider diagnostic",
            response.text,
        )


if __name__ == "__main__":
    unittest.main()