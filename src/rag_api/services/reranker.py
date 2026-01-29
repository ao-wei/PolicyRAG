from __future__ import annotations

import logging
from typing import Iterable

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from policy_rag_shared.config import settings
from policy_rag_shared.schemas import Chunk, Evidence

logger = logging.getLogger(__name__)

_RERANK_MODEL = None
_RERANK_TOKENIZER = None


def _load_reranker() -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    global _RERANK_MODEL, _RERANK_TOKENIZER
    if _RERANK_MODEL is None or _RERANK_TOKENIZER is None:
        logger.info("Loading reranker: %s", settings.RERANK_MODEL)
        _RERANK_TOKENIZER = AutoTokenizer.from_pretrained(settings.RERANK_MODEL)
        _RERANK_MODEL = AutoModelForSequenceClassification.from_pretrained(settings.RERANK_MODEL)
        _RERANK_MODEL.eval()
    return _RERANK_TOKENIZER, _RERANK_MODEL


def _truncate_text(text: str, max_chars: int = 1600) -> str:
    if len(text) <= max_chars:
        return text
    head = text[:800]
    tail = text[-800:]
    return f"{head}\n...\n{tail}"


def _score_pairs(query: str, docs: list[str]) -> list[float]:
    tokenizer, model = _load_reranker()
    inputs = tokenizer(
        [query] * len(docs),
        docs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    scores = logits.squeeze(-1).tolist()
    if isinstance(scores, float):
        return [scores]
    return [float(s) for s in scores]


def to_evidence_list(chunks: Iterable[Chunk]) -> list[Evidence]:
    evidences: list[Evidence] = []
    for idx, chunk in enumerate(chunks, start=1):
        evidences.append(
            Evidence(
                ref=idx,
                doc_id=str(chunk.doc_id or ""),
                page=int(chunk.page or 0),
                para_id=int(chunk.para_id or 0),
                text=chunk.llm_text or chunk.content,
            )
        )
    return evidences


def rerank_top_n(query: str, candidates: list[Chunk], top_n: int) -> list[Evidence]:
    if not candidates:
        return []
    top_n = min(top_n, len(candidates))
    top_candidates = candidates[:top_n]
    docs = [
        _truncate_text(chunk.llm_text or chunk.content)
        for chunk in top_candidates
    ]
    try:
        scores = _score_pairs(query, docs)
    except Exception as exc:
        logger.warning("Rerank failed, returning top candidates: %s", exc)
        return to_evidence_list(top_candidates)

    for chunk, score in zip(top_candidates, scores):
        chunk.rerank_score = score

    top_candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
    return to_evidence_list(top_candidates)


def score_candidates(query: str, candidates: list[Chunk]) -> None:
    if not candidates:
        return
    docs = [
        _truncate_text(chunk.llm_text or chunk.content)
        for chunk in candidates
    ]
    try:
        scores = _score_pairs(query, docs)
    except Exception as exc:
        logger.warning("Rerank fill failed: %s", exc)
        for chunk in candidates:
            if chunk.rerank_score is None:
                chunk.rerank_score = 0.0
        return

    for chunk, score in zip(candidates, scores):
        chunk.rerank_score = score
