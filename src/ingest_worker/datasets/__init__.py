from __future__ import annotations

import importlib
import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


@dataclass
class QueryItem:
    id: str
    query: str
    gold_ids: list[str]
    gold_texts: list[str]


@dataclass
class CorpusItem:
    passage_id: str
    doc_id: str
    text: str
    title: str | None
    metadata: dict[str, Any]


@dataclass
class RetrievalDataset:
    queries: list[QueryItem]
    corpus: list[CorpusItem]
    qrels: dict[str, dict[str, float]]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("data", [])
    return []


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return _read_jsonl(path)
    return _read_json(path)


def _pick_file(base: Path, stems: Iterable[str]) -> Path | None:
    for stem in stems:
        for suffix in (".jsonl", ".json"):
            candidate = base / f"{stem}{suffix}"
            if candidate.exists():
                return candidate
    return None


def _coerce_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if isinstance(value, str):
        return [value]
    return [str(value)]


def parse_corpus_records(records: Iterable[dict[str, Any]]) -> list[CorpusItem]:
    items: list[CorpusItem] = []
    for record in records:
        doc_id = (
            record.get("doc_id")
            or record.get("docid")
            or record.get("docId")
            or record.get("corpus-id")
            or record.get("corpus_id")
            or record.get("_id")
            or record.get("id")
            or record.get("passage_id")
        )
        if doc_id is None:
            continue
        doc_id = str(doc_id)
        passage_id = str(record.get("passage_id") or record.get("pid") or doc_id)
        text = (
            record.get("text")
            or record.get("contents")
            or record.get("passage")
            or record.get("document")
            or record.get("body")
            or ""
        )
        title = record.get("title")
        metadata = dict(record.get("metadata") or {})
        items.append(
            CorpusItem(
                passage_id=passage_id,
                doc_id=doc_id,
                text=str(text),
                title=str(title) if title is not None else None,
                metadata=metadata,
            )
        )
    return items


def parse_qrels_records(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for record in records:
        qid = (
            record.get("query_id")
            or record.get("query-id")
            or record.get("qid")
            or record.get("id")
        )
        doc_id = (
            record.get("doc_id")
            or record.get("doc-id")
            or record.get("docid")
            or record.get("corpus-id")
            or record.get("corpus_id")
        )
        if qid is None or doc_id is None:
            continue
        rel = record.get("relevance") or record.get("rel") or record.get("score") or 1
        try:
            rel_value = float(rel)
        except Exception:
            rel_value = 1.0
        if rel_value <= 0:
            continue
        qrels.setdefault(str(qid), {})[str(doc_id)] = rel_value
    return qrels


def parse_query_records(
    records: Iterable[dict[str, Any]],
    qrels: dict[str, dict[str, float]],
    corpus_map: dict[str, str],
) -> list[QueryItem]:
    queries: list[QueryItem] = []
    for idx, record in enumerate(records):
        qid = (
            record.get("query_id")
            or record.get("query-id")
            or record.get("qid")
            or record.get("_id")
            or record.get("id")
            or idx
        )
        query = (
            record.get("text")
            or record.get("query")
            or record.get("question")
            or record.get("user_input")
            or ""
        )
        if not query:
            continue
        qid_str = str(qid)
        gold_ids = [doc_id for doc_id, score in qrels.get(qid_str, {}).items() if score > 0]
        if not gold_ids:
            gold_ids = _coerce_list(record.get("gold_ids") or record.get("doc_ids") or record.get("docid"))
        gold_texts = _coerce_list(record.get("gold_texts") or record.get("gold") or record.get("answers"))
        if gold_ids and not gold_texts:
            gold_texts = [corpus_map.get(gid, "") for gid in gold_ids if corpus_map.get(gid)]
        queries.append(
            QueryItem(
                id=qid_str,
                query=str(query),
                gold_ids=gold_ids,
                gold_texts=gold_texts,
            )
        )
    return queries


def load_local_dataset(base: Path) -> RetrievalDataset:
    corpus_path = _pick_file(base, ["corpus", "docs", "documents"])
    queries_path = _pick_file(base, ["queries", "questions"])
    qrels_path = _pick_file(base, ["qrels", "qrel", "relevance"])

    if not corpus_path or not queries_path:
        logger.warning("Missing corpus or queries under %s", base)
        return RetrievalDataset(queries=[], corpus=[], qrels={})

    corpus_records = _load_records(corpus_path)
    corpus = parse_corpus_records(corpus_records)
    corpus_map = {item.doc_id: item.text for item in corpus}

    queries_records = _load_records(queries_path)
    qrels_records = _load_records(qrels_path) if qrels_path else []
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)

    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def load_retrieval_dataset(
    dataset: str,
    data_path: Path | None = None,
    retrieval_mode: str | None = None,
    split: str | None = None,
) -> RetrievalDataset:
    name = dataset.lower()
    if name == "miracl":
        from ingest_worker.datasets.miracl_adapter import load_miracl

        return load_miracl(data_path=data_path)
    if name == "slard":
        from ingest_worker.datasets.slard_adapter import load_slard

        return load_slard(data_path=data_path)
    if name in ("duretrieval", "dureader_retrieval"):
        from ingest_worker.datasets.duretrieval_adapter import load_duretrieval

        return load_duretrieval(data_path=data_path, split=split or "dev")
    if name == "lecardv2":
        from ingest_worker.datasets.lecardv2_adapter import load_lecardv2

        return load_lecardv2(data_path=data_path, retrieval_mode=retrieval_mode or "candidates")
    raise ValueError(f"Unknown dataset: {dataset}")


def _install_datasets() -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets>=2.0"])


def require_load_dataset():
    try:
        module = importlib.import_module("datasets")
        return module.load_dataset
    except Exception as exc:
        logger.info("datasets not available, installing: %s", exc)
        _install_datasets()
        module = importlib.import_module("datasets")
        return module.load_dataset
