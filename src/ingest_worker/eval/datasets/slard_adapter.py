from __future__ import annotations

import logging
from pathlib import Path

from ingest_worker.eval.datasets import DatasetSample, load_generic_json

logger = logging.getLogger(__name__)


def load_slard(max_questions: int | None = None) -> list[DatasetSample]:
    base = Path("data/datasets")
    for suffix in ("jsonl", "json"):
        path = base / f"slard.{suffix}"
        if path.exists():
            return load_generic_json(path, max_questions=max_questions)
    logger.warning("SLARD dataset not found under %s", base)
    return []
