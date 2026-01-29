from __future__ import annotations

import importlib
import os
import logging
from pathlib import Path
from typing import Any, Iterable

from ingest_worker.datasets import (
    RetrievalDataset,
    load_local_dataset,
    parse_corpus_records,
    parse_query_records,
    parse_qrels_records,
    require_load_dataset,
)

logger = logging.getLogger(__name__)


def _pick_split(dataset: Any, names: Iterable[str]) -> Any | None:
    for name in names:
        if name in dataset:
            return dataset[name]
    return None


def _call_load_dataset(
    load_dataset: Any,
    name: str,
    base_kwargs: dict[str, object],
) -> Any:
    try:
        return load_dataset(name, **base_kwargs)
    except TypeError as exc:
        if "token" in str(exc) and "token" in base_kwargs:
            kwargs = dict(base_kwargs)
            token = kwargs.pop("token", None)
            if token is not None:
                kwargs["use_auth_token"] = token
            return load_dataset(name, **kwargs)
        raise


def _load_from_hf(data_path: Path | None) -> RetrievalDataset:
    load_dataset = require_load_dataset()
    cache_dir = str(data_path) if data_path else None
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )
    base_kwargs: dict[str, object] = {}
    if cache_dir:
        base_kwargs["cache_dir"] = cache_dir
    if token:
        base_kwargs["token"] = token

    dataset = None
    last_error: Exception | None = None
    for name in ("slard", "SLARD"):
        try:
            dataset = _call_load_dataset(load_dataset, name, base_kwargs)
            break
        except Exception as exc:
            last_error = exc
            dataset = None

    if dataset is None:
        message = "Unable to load SLARD from HuggingFace"
        if last_error:
            message = f"{message}: {last_error}"
        raise RuntimeError(message)

    corpus_split = _pick_split(dataset, ["corpus", "docs", "documents"])
    queries_split = _pick_split(dataset, ["queries", "questions"])
    qrels_split = _pick_split(dataset, ["qrels", "qrel", "relevance"])
    if corpus_split is None or queries_split is None:
        raise RuntimeError("SLARD dataset missing corpus/queries splits")

    if qrels_split is None:
        raise RuntimeError("SLARD qrels split missing")

    corpus_records = [dict(item) for item in corpus_split]
    queries_records = [dict(item) for item in queries_split]
    qrels_records = [dict(item) for item in qrels_split]
    corpus = parse_corpus_records(corpus_records)
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def load_slard(data_path: Path | None = None) -> RetrievalDataset:
    try:
        return _load_from_hf(data_path)
    except Exception as exc:
        base = data_path or Path("data/datasets/slard")
        logger.warning("HF SLARD load failed, using local data from %s: %s", base, exc)
        return load_local_dataset(base)
