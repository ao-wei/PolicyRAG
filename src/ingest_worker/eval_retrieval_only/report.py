from __future__ import annotations

from typing import Any

from policy_rag_shared.schemas import Chunk


def preview_text(text: str, limit: int = 200) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit]


def serialize_top5(chunks: list[Chunk]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = chunk.llm_text or chunk.content or ""
        rows.append(
            {
                "rank": idx,
                "chunk_id": chunk.id,
                "doc_id": chunk.doc_id,
                "bm25_score": chunk.bm25_score,
                "dense_score": chunk.dense_score,
                "rrf_score": chunk.rrf_score,
                "rerank_score": chunk.rerank_score,
                "llm_text_preview": preview_text(text, 200),
            }
        )
    return rows


def build_failure(
    query_id: str,
    query: str,
    gold: list[str],
    top5: list[Chunk],
    first_hit_rank: int | None,
) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "query": query,
        "query_text": query,
        "gold": gold,
        "hit": first_hit_rank is not None,
        "first_hit_rank": first_hit_rank,
        "top5": serialize_top5(top5),
    }
