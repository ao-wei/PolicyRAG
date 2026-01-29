from __future__ import annotations

import json
import logging
from typing import Any

from policy_rag_shared.schemas import Chunk
from rag_api.services import milvus_store

logger = logging.getLogger(__name__)


def _build_chunk(hit_id: str, fields: dict[str, Any]) -> Chunk:
    metadata: dict[str, Any] = {}
    content = None
    if isinstance(fields, dict):
        metadata = fields.get("metadata") or {}
        content = fields.get("content")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            metadata = {}
    llm_text = None
    if isinstance(metadata, dict):
        llm_text = metadata.get("llm_text")
        retrieval_text = metadata.get("retrieval_text")
        if retrieval_text:
            content = retrieval_text
    return Chunk(
        id=hit_id,
        content=content or "",
        llm_text=llm_text,
        metadata=metadata or {},
        doc_id=metadata.get("doc_id") if isinstance(metadata, dict) else None,
        page=metadata.get("page") if isinstance(metadata, dict) else None,
        para_id=metadata.get("para_id") if isinstance(metadata, dict) else None,
    )


def retrieve_candidates_with_scores(
    query_text: str,
    query_vec: list[float],
    retrieve_k: int,
    rrf_k: int,
    use_bm25: bool = True,
) -> list[Chunk]:
    bm25_hits = milvus_store.sparse_search(query_text, retrieve_k) if use_bm25 else []
    dense_hits = milvus_store.dense_search(query_vec, retrieve_k)

    bm25_map: dict[str, tuple[float, int, dict]] = {}
    for idx, (hit_id, score, fields) in enumerate(bm25_hits, start=1):
        bm25_map[hit_id] = (score, idx, fields)

    dense_map: dict[str, tuple[float, int, dict]] = {}
    for idx, (hit_id, score, fields) in enumerate(dense_hits, start=1):
        dense_map[hit_id] = (score, idx, fields)

    ids = set(bm25_map.keys()) | set(dense_map.keys())
    chunks: list[Chunk] = []
    for hit_id in ids:
        fields = bm25_map.get(hit_id, dense_map.get(hit_id, (0.0, 0, {})))[2]
        chunk = _build_chunk(hit_id, fields)

        if hit_id in bm25_map:
            score, rank, _ = bm25_map[hit_id]
            chunk.bm25_score = score
            chunk.bm25_rank = rank
        if hit_id in dense_map:
            score, rank, _ = dense_map[hit_id]
            chunk.dense_score = score
            chunk.dense_rank = rank

        rrf_score = 0.0
        if chunk.bm25_rank:
            rrf_score += 1.0 / (rrf_k + chunk.bm25_rank)
        if chunk.dense_rank:
            rrf_score += 1.0 / (rrf_k + chunk.dense_rank)
        chunk.rrf_score = rrf_score
        chunks.append(chunk)

    chunks.sort(key=lambda c: c.rrf_score or 0.0, reverse=True)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.rrf_rank = idx

    if use_bm25:
        _fill_missing_bm25_scores(query_text, chunks, len(bm25_hits))
    _fill_missing_dense_scores(query_vec, chunks, len(dense_hits))

    return chunks[:retrieve_k]


def _fill_missing_bm25_scores(
    query_text: str,
    chunks: list[Chunk],
    bm25_count: int,
) -> None:
    missing_ids = [chunk.id for chunk in chunks if chunk.bm25_score is None]
    if not missing_ids:
        return
    filter_expr = milvus_store._build_id_filter(missing_ids)
    try:
        hits = milvus_store.sparse_search(
            query_text,
            len(missing_ids),
            filter_expr=filter_expr,
        )
    except Exception as exc:
        logger.warning("BM25 score fill failed: %s", exc)
        hits = []

    chunk_map = {chunk.id: chunk for chunk in chunks}
    for idx, (hit_id, score, _fields) in enumerate(hits, start=1):
        chunk = chunk_map.get(hit_id)
        if chunk and chunk.bm25_score is None:
            chunk.bm25_score = score
            chunk.bm25_rank = bm25_count + idx

    for chunk in chunks:
        if chunk.bm25_score is None:
            chunk.bm25_score = 0.0
        if chunk.bm25_rank is None:
            chunk.bm25_rank = 0


def _fill_missing_dense_scores(
    query_vec: list[float],
    chunks: list[Chunk],
    dense_count: int,
) -> None:
    missing_ids = [chunk.id for chunk in chunks if chunk.dense_score is None]
    if not missing_ids:
        return
    filter_expr = milvus_store._build_id_filter(missing_ids)
    try:
        hits = milvus_store.dense_search(query_vec, len(missing_ids), filter_expr=filter_expr)
    except Exception as exc:
        logger.warning("Dense score fill failed: %s", exc)
        hits = []

    chunk_map = {chunk.id: chunk for chunk in chunks}
    for idx, (hit_id, score, _fields) in enumerate(hits, start=1):
        chunk = chunk_map.get(hit_id)
        if chunk and chunk.dense_score is None:
            chunk.dense_score = score
            chunk.dense_rank = dense_count + idx

    for chunk in chunks:
        if chunk.dense_score is None:
            chunk.dense_score = 0.0
        if chunk.dense_rank is None:
            chunk.dense_rank = 0
