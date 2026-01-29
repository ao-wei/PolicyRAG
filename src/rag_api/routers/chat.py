from __future__ import annotations

import logging
import re
from typing import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from policy_rag_shared.schemas import ChatFinal, ChatRequest, Citation
from rag_api.services import citation_check, generator_qwen, prompt_templates, query_normalize, reranker, retriever, router as route_service
from rag_api.services.embedder import embed_query
from rag_api.services.sse import sse_event

logger = logging.getLogger(__name__)

router_api = APIRouter()


def _parse_citations(answer: str, top_k: int) -> list[int]:
    refs = re.findall(r"\[(\d+)\]", answer or "")
    refs_int = [int(r) for r in refs if r.isdigit()]
    return [r for r in refs_int if 1 <= r <= top_k]


def _collapse_duplicate_citations(text: str) -> str:
    return re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text)


def _dedupe_sentences(line: str) -> str:
    parts = re.split(r"(?<=[。；;])\s*", line)
    cleaned: list[str] = []
    prev_norm = ""
    for part in parts:
        norm = re.sub(r"\s+", "", part)
        if not norm:
            continue
        if norm == prev_norm:
            continue
        cleaned.append(part)
        prev_norm = norm
    return " ".join(cleaned)


def _postprocess_answer(answer: str) -> str:
    if not answer:
        return ""
    answer = _collapse_duplicate_citations(answer)
    lines = answer.splitlines()
    cleaned_lines: list[str] = []
    prev_norm = ""
    for line in lines:
        line = _collapse_duplicate_citations(line)
        line = _dedupe_sentences(line)
        norm = re.sub(r"\s+", "", line)
        if not norm:
            if cleaned_lines and cleaned_lines[-1] == "":
                continue
            cleaned_lines.append("")
            prev_norm = ""
            continue
        if norm == prev_norm:
            continue
        cleaned_lines.append(line)
        prev_norm = norm
    return "\n".join(cleaned_lines).strip()


def _fill_candidate_debug_fields(candidates: list) -> None:
    for idx, chunk in enumerate(candidates, start=1):
        if chunk.rank is None:
            chunk.rank = idx
        if chunk.text_preview is None:
            chunk.text_preview = chunk.llm_text or chunk.content or ""
        if chunk.bm25_score is None:
            chunk.bm25_score = 0.0
        if chunk.dense_score is None:
            chunk.dense_score = 0.0
        if chunk.bm25_rank is None:
            chunk.bm25_rank = 0
        if chunk.dense_rank is None:
            chunk.dense_rank = 0
        if chunk.rrf_score is None:
            chunk.rrf_score = 0.0
        if chunk.rrf_rank is None:
            chunk.rrf_rank = 0
        if chunk.rerank_score is None:
            chunk.rerank_score = 0.0


@router_api.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    try:
        normalized = query_normalize.normalize_query(req.query)
        if req.enable_rewrite:
            normalized = query_normalize.rewrite_query(normalized)
        route = route_service.route_chain.invoke(normalized)

        query_vec = embed_query(normalized)
        candidates = retriever.retrieve_candidates_with_scores(
            normalized, query_vec, req.retrieve_k, req.rrf_k
        )

        if req.use_rerank:
            evidences = reranker.rerank_top_n(normalized, candidates, req.top_k)
        else:
            evidences = reranker.to_evidence_list(candidates[: req.top_k])

        messages = prompt_templates.build_messages(route, req.query, evidences, req.history)
    except Exception as exc:
        logger.exception("Chat pipeline failed")
        message = str(exc)

        def error_stream(msg: str = message) -> Iterator[str]:
            yield sse_event("error", {"message": msg})

        return StreamingResponse(error_stream(), media_type="text/event-stream")

    def event_stream() -> Iterator[str]:
        yield sse_event("retrieval", {"evidences": [e.model_dump() for e in evidences]})

        answer_parts: list[str] = []
        for delta in generator_qwen.stream_chat(messages):
            answer_parts.append(delta)
            yield sse_event("delta", {"text": delta})

        answer = _postprocess_answer("".join(answer_parts))
        warnings = citation_check.citation_check(answer, req.top_k)
        refs = _parse_citations(answer, req.top_k)

        citations: list[Citation] = []
        for ref in refs:
            ev = evidences[ref - 1]
            citations.append(Citation(ref=ref, doc_id=ev.doc_id, page=ev.page, para_id=ev.para_id))

        final = ChatFinal(answer=answer, citations=citations, warnings=warnings)
        payload = final.model_dump()
        if req.debug:
            _fill_candidate_debug_fields(candidates)
            payload["debug"] = {
                "route": route,
                "normalized_query": normalized,
                "candidates_head": [c.model_dump() for c in candidates[:5]],
            }
        yield sse_event("final", payload)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


router = router_api
