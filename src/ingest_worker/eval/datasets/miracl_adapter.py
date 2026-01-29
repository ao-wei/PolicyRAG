from __future__ import annotations

import logging
from pathlib import Path

from ingest_worker.eval.datasets import DatasetSample, load_generic_json

logger = logging.getLogger(__name__)


def load_miracl(max_questions: int | None = None) -> list[DatasetSample]:
    base = Path("data/datasets")
    for suffix in ("jsonl", "json"):
        path = base / f"miracl.{suffix}"
        if path.exists():
            return load_generic_json(path, max_questions=max_questions)
    logger.warning("MIRACL dataset not found under %s", base)
    return []
