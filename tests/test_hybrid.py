import unittest
from hashlib import sha256

from app.ingestion.chunker import chunk_document
from app.ingestion.models import Document
from app.retrieval.hybrid import reciprocal_rank_fusion


def make_chunk(source: str):
    content = f"Example evidence from {source}"

    document = Document(
        source=source,
        title=source,
        content=content,
        content_hash=sha256(content.encode("utf-8")).hexdigest(),
    )

    return chunk_document(document)[0]


class ReciprocalRankFusionTests(unittest.TestCase):
    def setUp(self):
        self.a = make_chunk("a.md")
        self.b = make_chunk("b.md")
        self.c = make_chunk("c.md")

    def test_shared_candidate_accumulates_both_contributions(self):
        results = reciprocal_rank_fusion(
            rankings=[
                [self.a, self.b],
                [self.b, self.c],
            ],
            rank_constant=60,
        )

        self.assertEqual(results[0].chunk.chunk_id, self.b.chunk_id)
        self.assertAlmostEqual(
            results[0].score,
            1 / 62 + 1 / 61,
        )

    def test_duplicate_within_one_list_is_not_double_counted(self):
        results = reciprocal_rank_fusion(
            rankings=[[self.a, self.a]],
        )

        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0].score, 1 / 61)

    def test_empty_rankings_return_no_results(self):
        self.assertEqual(
            reciprocal_rank_fusion([[], []]),
            [],
        )

    def test_top_k_limits_results(self):
        results = reciprocal_rank_fusion(
            rankings=[[self.a, self.b, self.c]],
            top_k=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.chunk_id, self.a.chunk_id)

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[self.a]], top_k=0)

        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[self.a]], rank_constant=0)


if __name__ == "__main__":
    unittest.main()