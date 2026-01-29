from __future__ import annotations

import logging
import os
from pathlib import Path
import json
from typing import Any, Iterable

from ingest_worker.datasets import (
    RetrievalDataset,
    parse_corpus_records,
    parse_query_records,
    parse_qrels_records,
    require_load_dataset,
)

logger = logging.getLogger(__name__)


def _get_token() -> str | None:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )


def _base_kwargs(data_path: Path | None) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if data_path:
        kwargs["cache_dir"] = str(data_path)
    token = _get_token()
    if token:
        kwargs["token"] = token
    return kwargs


def _call_load_dataset(load_dataset: Any, name: str, config: str, split: str, kwargs: dict[str, object]) -> Any:
    try:
        return load_dataset(name, config, split=split, **kwargs)
    except TypeError as exc:
        if "token" in str(exc) and "token" in kwargs:
            patched = dict(kwargs)
            token = patched.pop("token", None)
            if token is not None:
                patched["use_auth_token"] = token
            return load_dataset(name, config, split=split, **patched)
        raise


def _load_json_dataset(path: Path) -> list[dict[str, Any]]:
    load_dataset = require_load_dataset()
    dataset = load_dataset("json", data_files=str(path), split="train")
    return [dict(row) for row in dataset]


def _first_existing(base: Path, names: Iterable[str]) -> Path | None:
    for name in names:
        candidate = base / name
        if candidate.exists():
            return candidate
    return None


def _load_pool_ids(path: Path) -> set[str]:
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        records: list[dict[str, Any]] = []
        if isinstance(data, dict):
            for qid, docs in data.items():
                records.append({"query_id": qid, "doc_ids": docs})
        elif isinstance(data, list):
            records = [item for item in data if isinstance(item, dict)]
        else:
            records = []
    else:
        records = _load_json_dataset(path)

    pool_ids: set[str] = set()
    for record in records:
        doc_ids = (
            record.get("doc_ids")
            or record.get("docid_list")
            or record.get("docs")
            or record.get("candidates")
        )
        if isinstance(doc_ids, list):
            for doc_id in doc_ids:
                if doc_id is not None:
                    pool_ids.add(str(doc_id))
        else:
            doc_id = record.get("doc_id") or record.get("docid") or record.get("corpus_id") or record.get("corpus-id")
            if doc_id is not None:
                pool_ids.add(str(doc_id))
    return pool_ids


def _load_from_hf(data_path: Path | None) -> RetrievalDataset:
    load_dataset = require_load_dataset()
    kwargs = _base_kwargs(data_path)
    corpus_records = _call_load_dataset(load_dataset, "mteb/LeCaRDv2", "corpus", "corpus", kwargs)
    queries_records = _call_load_dataset(load_dataset, "mteb/LeCaRDv2", "queries", "queries", kwargs)
    qrels_records = _call_load_dataset(load_dataset, "mteb/LeCaRDv2", "default", "test", kwargs)
    corpus = parse_corpus_records(corpus_records)
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def _load_from_local(data_path: Path, retrieval_mode: str) -> RetrievalDataset:
    corpus_path = _first_existing(
        data_path,
        [
            "candidates.jsonl",
            "candidates.json",
            "corpus.jsonl",
            "corpus.json",
        ],
    )
    queries_path = _first_existing(data_path, ["queries.jsonl", "queries.json"])
    qrels_path = _first_existing(
        data_path,
        [
            "qrels/test.jsonl",
            "qrels/test.json",
            "qrels.jsonl",
            "qrels.json",
        ],
    )
    if not corpus_path:
        raise FileNotFoundError(f"Missing candidates/corpus file under {data_path}")
    if not queries_path:
        raise FileNotFoundError(f"Missing queries file under {data_path}")
    if not qrels_path:
        raise FileNotFoundError(f"Missing qrels file under {data_path}")

    corpus_records = _load_json_dataset(corpus_path)
    if retrieval_mode == "ranking_pool":
        pool_path = _first_existing(
            data_path,
            [
                "ranking_pool.jsonl",
                "ranking_pool.json",
                "ranking_pool/test.jsonl",
                "ranking_pool/test.json",
            ],
        )
        if not pool_path:
            raise FileNotFoundError(f"Missing ranking_pool file under {data_path}")
        pool_ids = _load_pool_ids(pool_path)
        filtered_records: list[dict[str, Any]] = []
        for rec in corpus_records:
            doc_id = (
                rec.get("id")
                or rec.get("doc_id")
                or rec.get("docid")
                or rec.get("corpus_id")
                or rec.get("corpus-id")
            )
            if doc_id is not None and str(doc_id) in pool_ids:
                filtered_records.append(rec)
        corpus_records = filtered_records

    queries_records = _load_json_dataset(queries_path)
    qrels_records = _load_json_dataset(qrels_path)
    corpus = parse_corpus_records(corpus_records)
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def load_lecardv2(data_path: Path | None = None, retrieval_mode: str = "candidates") -> RetrievalDataset:
    mode = retrieval_mode.lower()
    if mode not in {"candidates", "ranking_pool"}:
        raise ValueError(f"Unknown retrieval_mode: {retrieval_mode}")
    try:
        data = _load_from_hf(data_path)
        if mode == "ranking_pool":
            raise RuntimeError("ranking_pool requires local data")
        if mode == "candidates" and data_path:
            candidates_path = _first_existing(data_path, ["candidates.jsonl", "candidates.json"])
            if candidates_path and len(data.corpus) < 50000:
                logger.warning("HF corpus size=%s looks too small, using local candidates from %s", len(data.corpus), candidates_path)
                return _load_from_local(data_path, mode)
        return data
    except Exception as exc:
        base = data_path or Path("data/datasets/lecardv2")
        logger.warning("HF LeCaRDv2 load failed, using local data from %s: %s", base, exc)
        return _load_from_local(base, mode)
