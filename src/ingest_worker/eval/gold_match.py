from __future__ import annotations

import logging

from ingest_worker.services.embedder import embed_texts

logger = logging.getLogger(__name__)


def is_gold_match(gold_text: str, evidence_llm_text: str) -> bool:
    if not gold_text or not evidence_llm_text:
        return False
    if gold_text in evidence_llm_text or evidence_llm_text in gold_text:
        return True
    try:
        emb = embed_texts([gold_text, evidence_llm_text])
        score = sum(a * b for a, b in zip(emb[0], emb[1]))
        return score >= 0.88
    except Exception as exc:
        logger.warning("Embedding match failed: %s", exc)
        return False
