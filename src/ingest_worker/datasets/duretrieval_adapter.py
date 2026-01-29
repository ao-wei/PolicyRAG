from __future__ import annotations

import logging
import os
from pathlib import Path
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


def _merge_title_text(items):
    merged = []
    for item in items:
        text = item.text
        if item.title:
            text = f"{item.title}\n{text}" if text else item.title
        merged.append(
            item.__class__(
                passage_id=item.passage_id,
                doc_id=item.doc_id,
                text=text,
                title=item.title,
                metadata=item.metadata,
            )
        )
    return merged


def _load_parquet_dir(base: Path, label: str, split: str) -> list[dict[str, Any]]:
    if not base.exists():
        raise FileNotFoundError(f"Missing {label} directory: {base}")
    files = sorted(base.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"Missing {label} parquet for split {split} under {base}")
    load_dataset = require_load_dataset()
    dataset = load_dataset("parquet", data_files=[str(p) for p in files], split="train")
    return [dict(row) for row in dataset]


def _load_from_hf(data_path: Path | None, split: str) -> RetrievalDataset:
    load_dataset = require_load_dataset()
    kwargs = _base_kwargs(data_path)
    corpus_records = _call_load_dataset(load_dataset, "mteb/DuRetrieval", "corpus", split, kwargs)
    queries_records = _call_load_dataset(load_dataset, "mteb/DuRetrieval", "queries", split, kwargs)
    qrels_records = _call_load_dataset(load_dataset, "mteb/DuRetrieval", "default", split, kwargs)
    corpus = _merge_title_text(parse_corpus_records(corpus_records))
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def _load_from_local(data_path: Path, split: str) -> RetrievalDataset:
    corpus_dir = data_path / "corpus"
    queries_dir = data_path / "queries"
    qrels_dir = data_path / "data"
    corpus_records = _load_parquet_dir(corpus_dir, "corpus", split)
    queries_records = _load_parquet_dir(queries_dir, "queries", split)
    qrels_records = _load_parquet_dir(qrels_dir, "qrels", split)
    corpus = _merge_title_text(parse_corpus_records(corpus_records))
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def load_duretrieval(data_path: Path | None = None, split: str = "dev") -> RetrievalDataset:
    try:
        return _load_from_hf(data_path, split)
    except Exception as exc:
        base = data_path or Path("data/datasets/duretrieval")
        logger.warning("HF DuRetrieval load failed, using local data from %s: %s", base, exc)
        return _load_from_local(base, split)
