from __future__ import annotations

import math
from typing import Iterable


def compute_hit_mrr(ranks: Iterable[int | None], top_k: int = 5) -> dict[str, float]:
    hits = 0
    mrr_sum = 0.0
    total = 0
    for rank in ranks:
        total += 1
        if rank is None or rank <= 0 or rank > top_k:
            continue
        hits += 1
        mrr_sum += 1.0 / rank
    if total == 0:
        return {f"Hit@{top_k}": 0.0, f"MRR@{top_k}": 0.0}
    return {f"Hit@{top_k}": hits / total, f"MRR@{top_k}": mrr_sum / total}


def compute_recall_at_k(recall_sum: float, total: int) -> float:
    if total <= 0:
        return 0.0
    return recall_sum / total


def compute_ndcg_at_k(retrieved_rels: Iterable[float], gold_rels: Iterable[float], k: int) -> float:
    rels = list(retrieved_rels)[:k]
    if not rels:
        return 0.0
    dcg = 0.0
    for idx, rel in enumerate(rels, start=1):
        dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)
    ideal = sorted([float(v) for v in gold_rels], reverse=True)[:k]
    if not ideal:
        return 0.0
    idcg = 0.0
    for idx, rel in enumerate(ideal, start=1):
        idcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)
    if idcg == 0:
        return 0.0
    return dcg / idcg
