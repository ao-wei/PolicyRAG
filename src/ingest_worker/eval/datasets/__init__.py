from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


@dataclass
class DatasetSample:
    qid: str
    query: str
    gold_evidence: list[str]


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _read_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("data", [])
    return []


def load_dataset(name: str, max_questions: int | None = None) -> list[DatasetSample]:
    name = name.lower()
    if name == "slard":
        from ingest_worker.eval.datasets.slard_adapter import load_slard

        samples = load_slard(max_questions=max_questions)
    elif name == "miracl":
        from ingest_worker.eval.datasets.miracl_adapter import load_miracl

        samples = load_miracl(max_questions=max_questions)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return samples


def load_generic_json(path: Path, max_questions: int | None = None) -> list[DatasetSample]:
    if path.suffix == ".jsonl":
        records = _read_jsonl(path)
    else:
        records = _read_json(path)

    samples: list[DatasetSample] = []
    for idx, record in enumerate(records):
        query = record.get("query") or record.get("question") or ""
        gold = record.get("gold_evidence") or record.get("gold") or record.get("answers") or []
        if isinstance(gold, str):
            gold_list = [gold]
        else:
            gold_list = [str(item) for item in gold]
        if not query:
            continue
        samples.append(DatasetSample(qid=str(record.get("id", idx)), query=query, gold_evidence=gold_list))
        if max_questions and len(samples) >= max_questions:
            break
    return samples
