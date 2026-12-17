from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10, strict=True)
    method: Literal["keyword", "semantic"] = "keyword"

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("query must not be blank")

        return cleaned


class SearchHit(BaseModel):
    chunk_id: str
    source: str
    title: str
    document_hash: str
    chunk_index: int
    start_word: int
    end_word: int
    content: str
    score: float = Field(ge=-1, le=1)
    matched_terms: list[str]


class SearchResponse(BaseModel):
    query: str
    retrieval_method: Literal["keyword-coverage", "semantic-cosine"]
    results: list[SearchHit]

class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("question must not be blank")

        return cleaned


class AnswerSource(BaseModel):
    label: str
    chunk_id: str
    source: str
    title: str
    content: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    retrieval_method: Literal["hybrid-rrf"] = "hybrid-rrf"
    sources: list[AnswerSource]
    omitted_chunks: int = Field(ge=0)