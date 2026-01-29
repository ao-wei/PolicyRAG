from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class Chunk(BaseModel):
    id: str
    content: str
    llm_text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    doc_id: str | None = None
    page: int | None = None
    para_id: int | None = None

    bm25_score: float | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None

    rank: int | None = None
    text_preview: str | None = None


class Evidence(BaseModel):
    ref: int
    doc_id: str
    page: int
    para_id: int
    text: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    retrieve_k: int = 50
    use_rerank: bool = True
    rrf_k: int = 60


class SearchResponse(BaseModel):
    query: str
    normalized_query: str
    candidates: list[Chunk]
    topk: list[Evidence]


class ChatRequest(BaseModel):
    query: str
    history: list[dict[str, str]] = Field(default_factory=list)
    top_k: int = 5
    retrieve_k: int = 50
    use_rerank: bool = True
    debug: bool = False
    rrf_k: int = 60
    enable_rewrite: bool = False


class Citation(BaseModel):
    ref: int
    doc_id: str
    page: int
    para_id: int


class ChatFinal(BaseModel):
    answer: str
    citations: list[Citation]
    warnings: list[str] = Field(default_factory=list)
    debug: dict[str, Any] | None = None
