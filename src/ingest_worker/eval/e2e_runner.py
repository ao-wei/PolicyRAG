from __future__ import annotations

import logging
import re
from datetime import datetime

from ingest_worker.eval.datasets import load_dataset
from ingest_worker.eval.gold_match import is_gold_match
from ingest_worker.eval.metrics import (
    citation_precision,
    citation_recall,
    mrr_at_k,
    no_citation_rate,
    recall_at_k,
    unsupported_rate,
)
from policy_rag_shared.config import settings
from rag_api.services import generator_qwen, prompt_templates, query_normalize, reranker, retriever, router
from rag_api.services.embedder import embed_query

logger = logging.getLogger(__name__)


def _parse_citations(answer: str) -> list[int]:
    refs = re.findall(r"\[(\d+)\]", answer)
    return [int(r) for r in refs if r.isdigit()]


def run_e2e_eval(dataset: str, top_k: int = 5, max_questions: int = 200) -> dict:
    samples = load_dataset(dataset, max_questions=max_questions)
    if not samples:
        logger.warning("No samples loaded for %s", dataset)
        return {"dataset": dataset, "metrics": {}, "samples": []}

    metrics = {
        "recall@5": [],
        "mrr@5": [],
        "citation_precision": [],
        "citation_recall": [],
        "unsupported_rate": [],
        "no_citation_rate": [],
    }
    failures: list[dict] = []

    for sample in samples:
        normalized_query = query_normalize.normalize_query(sample.query)
        route = router.route_chain.invoke(normalized_query)

        query_vec = embed_query(normalized_query)
        candidates = retriever.retrieve_candidates_with_scores(
            normalized_query, query_vec, settings.RETRIEVE_K, settings.RRF_K
        )

        if settings.RETRIEVE_K < top_k:
            logger.warning("RETRIEVE_K < top_k, adjusting top_k")
            top_k = min(top_k, settings.RETRIEVE_K)

        if candidates:
            evidences = reranker.rerank_top_n(normalized_query, candidates, top_k)
        else:
            evidences = []

        hits = [any(is_gold_match(g, ev.text) for g in sample.gold_evidence) for ev in evidences]
        ranks = [idx + 1 for idx, hit in enumerate(hits) if hit]

        metrics["recall@5"].append(recall_at_k(hits, top_k))
        metrics["mrr@5"].append(mrr_at_k(ranks, top_k))

        messages = prompt_templates.build_messages(route, sample.query, evidences, history=[])
        answer = generator_qwen.nonstream_chat(messages)
        cited_refs = _parse_citations(answer)
        cited_refs = [r for r in cited_refs if 1 <= r <= len(evidences)]
        cited_evidences = [evidences[r - 1] for r in cited_refs]

        supported = 0
        for cited in cited_evidences:
            if any(is_gold_match(g, cited.text) for g in sample.gold_evidence):
                supported += 1

        metrics["citation_precision"].append(citation_precision(supported, len(cited_refs)))
        metrics["citation_recall"].append(citation_recall(supported, len(sample.gold_evidence)))
        metrics["unsupported_rate"].append(unsupported_rate(supported, len(cited_refs)))
        metrics["no_citation_rate"].append(no_citation_rate(len(cited_refs)))

        if len(cited_refs) == 0 or supported == 0:
            failures.append(
                {
                    "qid": sample.qid,
                    "query": sample.query,
                    "route": route,
                    "answer": answer,
                    "citations": cited_refs,
                    "gold": sample.gold_evidence,
                }
            )

    def avg(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    summary = {k: avg(v) for k, v in metrics.items()}

    return {
        "dataset": dataset,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "settings": {
            "top_k": top_k,
            "retrieve_k": settings.RETRIEVE_K,
            "rrf_k": settings.RRF_K,
            "qwen_model": settings.QWEN_MODEL,
            "embed_model": settings.EMBED_MODEL,
            "rerank_model": settings.RERANK_MODEL,
        },
        "metrics": summary,
        "failures": failures,
        "sample_count": len(samples),
    }
