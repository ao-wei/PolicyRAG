from __future__ import annotations


def recall_at_k(hits: list[bool], k: int) -> float:
    if not hits:
        return 0.0
    return 1.0 if any(hits[:k]) else 0.0


def mrr_at_k(ranks: list[int], k: int) -> float:
    for rank in ranks:
        if 1 <= rank <= k:
            return 1.0 / rank
    return 0.0


def citation_precision(num_supported: int, num_cited: int) -> float:
    if num_cited == 0:
        return 0.0
    return num_supported / num_cited


def citation_recall(num_supported: int, num_gold: int) -> float:
    if num_gold == 0:
        return 0.0
    return num_supported / num_gold


def unsupported_rate(num_supported: int, num_cited: int) -> float:
    if num_cited == 0:
        return 0.0
    return max(0.0, (num_cited - num_supported) / num_cited)


def no_citation_rate(num_cited: int) -> float:
    return 1.0 if num_cited == 0 else 0.0
