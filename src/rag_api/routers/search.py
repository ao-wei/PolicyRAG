from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from policy_rag_shared.schemas import SearchRequest, SearchResponse
from rag_api.services import query_normalize, reranker, retriever
from rag_api.services.embedder import embed_query

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    try:
        normalized = query_normalize.normalize_query(req.query)
        query_vec = embed_query(normalized)
        candidates = retriever.retrieve_candidates_with_scores(
            normalized, query_vec, req.retrieve_k, req.rrf_k
        )

        for idx, chunk in enumerate(candidates, start=1):
            chunk.rank = idx
            chunk.text_preview = chunk.llm_text or chunk.content

        if req.use_rerank:
            topk = reranker.rerank_top_n(normalized, candidates, req.top_k)
            missing = [chunk for chunk in candidates if chunk.rerank_score is None]
            if missing:
                reranker.score_candidates(normalized, missing)
        else:
            topk = reranker.to_evidence_list(candidates[: req.top_k])

        return SearchResponse(
            query=req.query,
            normalized_query=normalized,
            candidates=candidates,
            topk=topk,
        )
    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
