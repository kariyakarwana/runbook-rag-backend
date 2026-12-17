from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from app.ingestion.section_chunker import chunk_document_by_section
from app.ingestion.loader import load_documents
from app.ingestion.models import Chunk
from app.retrieval.keyword import KeywordRetriever, SearchResult
from app.retrieval.semantic import SemanticRetriever

from app.schemas import (
    AnswerRequest,
    AnswerResponse,
    AnswerSource,
    SearchHit,
    SearchRequest,
    SearchResponse
)

from app.generation.context import prepare_context
from app.generation.groq_client import GenerationError, generate_answer
from app.retrieval.hybrid import HybridRetriever

from pathlib import Path


EMBEDDING_CACHE_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "cache"
    / "embeddings"
)

class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    chunks: list[Chunk] = []

    for document in load_documents():
        chunks.extend(
            chunk_document_by_section(
                document,
                chunk_size=60,
                overlap=15,
            )
        )

    keyword_retriever = KeywordRetriever(chunks)
    semantic_retriever = SemanticRetriever(
        chunks,
        cache_dir=EMBEDDING_CACHE_DIR,
    )

    print(
        f"Document embedding cache: {semantic_retriever.cache_status}"
    )

    application.state.keyword_retriever = keyword_retriever
    application.state.semantic_retriever = semantic_retriever

    try:
        yield
    finally:
        del application.state.keyword_retriever
        del application.state.semantic_retriever


app = FastAPI(
    title="Runbook RAG API",
    description="Backend API for the Runbook RAG engineering knowledge assistant.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check whether the API is responding",
)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="runbook-rag-api",
        version=app.version,
    )


@app.post(
    "/search",
    response_model=SearchResponse,
    tags=["Retrieval"],
    summary="Retrieve passages using keyword or semantic search",
)
def search_documents(
    payload: SearchRequest,
    request: Request,
) -> SearchResponse:
    if payload.method == "semantic":
        semantic_retriever: SemanticRetriever = (
            request.app.state.semantic_retriever
        )

        try:
            matches = semantic_retriever.search(
                query=payload.query,
                top_k=payload.top_k,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        method = "semantic-cosine"

    else:
        keyword_retriever: KeywordRetriever = (
            request.app.state.keyword_retriever
        )

        matches = keyword_retriever.search(
            query=payload.query,
            top_k=payload.top_k,
        )

        method = "keyword-coverage"

    hits = [
        SearchHit(
            chunk_id=match.chunk.chunk_id,
            source=match.chunk.source,
            title=match.chunk.title,
            document_hash=match.chunk.document_hash,
            chunk_index=match.chunk.chunk_index,
            start_word=match.chunk.start_word,
            end_word=match.chunk.end_word,
            content=match.chunk.content,
            score=match.score,
            matched_terms=(
                list(match.matched_terms)
                if isinstance(match, SearchResult)
                else []
            ),
        )
        for match in matches
    ]

    return SearchResponse(
        query=payload.query,
        retrieval_method=method,
        results=hits,
    )


@app.post(
    "/answer",
    response_model=AnswerResponse,
    tags=["Generation"],
    summary="Generate an answer using retrieved documentation",
)
def answer_question(
    payload: AnswerRequest,
    request: Request,
) -> AnswerResponse:
    retriever = HybridRetriever(
        keyword=request.app.state.keyword_retriever,
        semantic=request.app.state.semantic_retriever,
        candidate_k=6,
        rank_constant=60,
    )

    try:
        matches = retriever.search(
            payload.question,
            top_k=3,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    context = prepare_context(
        [match.chunk for match in matches]
    )

    try:
        answer = generate_answer(
            payload.question,
            context,
        )
    except GenerationError:
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not produce a validated answer. "
                "Please try again later."
            ),
        ) from None

    return AnswerResponse(
        question=payload.question,
        answer=answer,
        sources=[
            AnswerSource(
                label=source.label,
                chunk_id=source.chunk_id,
                source=source.source,
                title=source.title,
                content=source.content,
            )
            for source in context.sources
        ],
        omitted_chunks=context.omitted_chunks,
    )