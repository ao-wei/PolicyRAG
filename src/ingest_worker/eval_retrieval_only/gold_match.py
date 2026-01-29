from __future__ import annotations

import logging
from typing import Iterable

from ingest_worker.services.embedder import embed_texts
from policy_rag_shared.schemas import Chunk
from policy_rag_shared.utils.text import clean_text, normalize_whitespace

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    return normalize_whitespace(clean_text(text)).lower()


def _dot(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def extract_candidate_ids(chunk: Chunk) -> list[str]:
    ids = {str(chunk.id or "")}
    metadata = chunk.metadata if isinstance(chunk.metadata, dict) else {}
    for key in ("passage_id", "doc_id", "source_doc_id", "docid", "id"):
        value = metadata.get(key)
        if value is not None:
            ids.add(str(value))
    return [item for item in ids if item]


class GoldMatcher:
    def __init__(self, sim_threshold: float) -> None:
        self.sim_threshold = sim_threshold
        self._embed_cache: dict[str, list[float]] = {}

    def _embed(self, text: str) -> list[float]:
        cached = self._embed_cache.get(text)
        if cached is not None:
            return cached
        vec = embed_texts([text])[0]
        self._embed_cache[text] = vec
        return vec

    def match(
        self,
        chunk: Chunk,
        gold_ids: Iterable[str],
        gold_texts: Iterable[str],
    ) -> bool:
        gold_ids_list = [str(item) for item in gold_ids if item]
        gold_texts_list = [str(item) for item in gold_texts if item]
        candidate_ids = extract_candidate_ids(chunk)

        if gold_ids_list and candidate_ids:
            if any(gid in candidate_ids for gid in gold_ids_list):
                return True

        if not gold_texts_list:
            return False

        candidate_text = chunk.llm_text or chunk.content or ""
        candidate_norm = _normalize(candidate_text)
        for gold in gold_texts_list:
            gold_norm = _normalize(gold)
            if gold_norm and gold_norm in candidate_norm:
                return True

        try:
            candidate_vec = self._embed(candidate_text)
        except Exception as exc:
            logger.warning("Embedding candidate failed: %s", exc)
            return False

        for gold in gold_texts_list:
            try:
                gold_vec = self._embed(gold)
            except Exception as exc:
                logger.warning("Embedding gold failed: %s", exc)
                continue
            if _dot(candidate_vec, gold_vec) >= self.sim_threshold:
                return True
        return False
