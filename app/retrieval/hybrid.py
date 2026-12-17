from dataclasses import dataclass

from app.ingestion.models import Chunk
from app.retrieval.keyword import KeywordRetriever
from app.retrieval.semantic import SemanticRetriever


@dataclass(frozen=True)
class HybridResult:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(
    rankings: list[list[Chunk]],
    top_k: int = 3,
    rank_constant: int = 60,
) -> list[HybridResult]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if rank_constant < 1:
        raise ValueError("rank_constant must be at least one")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for ranking in rankings:
        seen: set[str] = set()

        for rank, chunk in enumerate(ranking, start=1):
            if chunk.chunk_id in seen:
                continue

            seen.add(chunk.chunk_id)
            chunks_by_id[chunk.chunk_id] = chunk

            contribution = 1.0 / (rank_constant + rank)

            scores[chunk.chunk_id] = (
                scores.get(chunk.chunk_id, 0.0) + contribution
            )

    results = [
        HybridResult(
            chunk=chunks_by_id[chunk_id],
            score=score,
        )
        for chunk_id, score in scores.items()
    ]

    results.sort(
        key=lambda result: (
            -result.score,
            result.chunk.source,
            result.chunk.chunk_index,
            result.chunk.chunk_id,
        )
    )

    return results[:top_k]


class HybridRetriever:
    def __init__(
        self,
        keyword: KeywordRetriever,
        semantic: SemanticRetriever,
        candidate_k: int = 6,
        rank_constant: int = 60,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")

        if rank_constant < 1:
            raise ValueError("rank_constant must be at least one")

        self._keyword = keyword
        self._semantic = semantic
        self._candidate_k = candidate_k
        self._rank_constant = rank_constant

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[HybridResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not query.strip():
            return []

        candidate_count = max(self._candidate_k, top_k)

        keyword_results = self._keyword.search(
            query,
            top_k=candidate_count,
        )
        semantic_results = self._semantic.search(
            query,
            top_k=candidate_count,
        )

        rankings = [
            [result.chunk for result in keyword_results],
            [result.chunk for result in semantic_results],
        ]

        return reciprocal_rank_fusion(
            rankings,
            top_k=top_k,
            rank_constant=self._rank_constant,
        )