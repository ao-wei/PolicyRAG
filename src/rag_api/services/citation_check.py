from __future__ import annotations

import re


def citation_check(answer: str, top_k: int) -> list[str]:
    warnings: list[str] = []
    refs = re.findall(r"\[(\d+)\]", answer or "")
    refs_int = [int(r) for r in refs if r.isdigit()]
    if not refs_int:
        warnings.append("missing_citation")
        return warnings
    invalid = [r for r in refs_int if r < 1 or r > top_k]
    if invalid:
        warnings.append("citation_out_of_range")
    return warnings
