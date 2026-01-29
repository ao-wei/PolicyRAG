from __future__ import annotations

import csv
import gzip
import importlib
import json
import logging
import os
import urllib.request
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


def _download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_topics_tsv(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with _open_text(path) as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                continue
            records.append({"query_id": row[0], "query": row[1]})
    return records


def _parse_qrels_tsv(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with _open_text(path) as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 4:
                continue
            records.append(
                {
                    "query_id": row[0],
                    "doc_id": row[2],
                    "relevance": row[3],
                }
            )
    return records


def _parse_corpus_tsv(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with _open_text(path) as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if row[0].lower() in ("docid", "doc_id"):
                continue
            if len(row) >= 3:
                docid, title, text = row[0], row[1], row[2]
            elif len(row) == 2:
                docid, title, text = row[0], "", row[1]
            else:
                continue
            records.append({"docid": docid, "title": title, "text": text})
    return records


def _parse_corpus_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _parse_corpus_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover - only when datasets missing
        raise RuntimeError("datasets is required to read parquet") from exc
    data = load_dataset("parquet", data_files=str(path))["train"]
    return [dict(row) for row in data]


def _require_hf_hub():
    try:
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
    except Exception as exc:
        raise RuntimeError("huggingface_hub not available") from exc
    return hf_hub_download, list_repo_files


def _select_corpus_file(files: list[str], lang: str) -> str | None:
    candidates = [
        name
        for name in files
        if lang in name and ("corpus" in name or "miracl-corpus" in name)
    ]
    if not candidates:
        candidates = [name for name in files if lang in name]
    if not candidates:
        return None
    preferred_exts = [".tsv", ".tsv.gz", ".jsonl", ".jsonl.gz", ".parquet"]

    def _score(name: str) -> tuple[int, int]:
        ext_idx = next((i for i, ext in enumerate(preferred_exts) if name.endswith(ext)), len(preferred_exts))
        return (ext_idx, len(name))

    candidates.sort(key=_score)
    return candidates[0]


def _load_miracl_corpus_from_hf(lang: str, data_path: Path | None, token: str | None) -> list[dict[str, Any]]:
    hf_download, list_repo_files = _require_hf_hub()
    repo_id = "miracl/miracl-corpus"
    files = list_repo_files(repo_id, repo_type="dataset", token=token)
    filename = _select_corpus_file(files, lang)
    if not filename:
        raise RuntimeError(f"miracl-corpus file not found for lang={lang}")
    path = Path(
        hf_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=str(data_path) if data_path else None,
            token=token,
        )
    )
    if path.suffixes[-2:] == [".jsonl", ".gz"]:
        return _parse_corpus_jsonl(path)
    if path.suffixes[-2:] == [".tsv", ".gz"]:
        return _parse_corpus_tsv(path)
    if path.suffix == ".jsonl":
        return _parse_corpus_jsonl(path)
    if path.suffix == ".tsv":
        return _parse_corpus_tsv(path)
    if path.suffix == ".parquet":
        return _parse_corpus_parquet(path)
    raise RuntimeError(f"Unsupported corpus file format: {path}")


def _miracl_urls(lang: str, split: str) -> tuple[str, str | None]:
    suffix_map = {"train": "train", "dev": "dev", "testb": "test-b", "testa": "test-a"}
    suffix = suffix_map.get(split.lower(), "train")
    base = f"https://huggingface.co/datasets/miracl/miracl/resolve/main/miracl-v1.0-{lang}"
    topics_url = f"{base}/topics/topics.miracl-v1.0-{lang}-{suffix}.tsv"
    qrels_url = None
    if suffix in ("train", "dev"):
        qrels_url = f"{base}/qrels/qrels.miracl-v1.0-{lang}-{suffix}.tsv"
    return topics_url, qrels_url


def _load_miracl_manual(data_path: Path | None, token: str | None) -> RetrievalDataset:
    lang = os.environ.get("MIRACL_LANG", "zh")
    split = os.environ.get("MIRACL_SPLIT", "train")
    base = data_path or Path("data/datasets/miracl")
    base.mkdir(parents=True, exist_ok=True)

    topics_url, qrels_url = _miracl_urls(lang, split)
    topics_path = base / f"miracl-{lang}-{split}-topics.tsv"
    qrels_path = base / f"miracl-{lang}-{split}-qrels.tsv"
    if not topics_path.exists():
        _download_url(topics_url, topics_path)
    if qrels_url and not qrels_path.exists():
        _download_url(qrels_url, qrels_path)

    queries_records = _parse_topics_tsv(topics_path)
    qrels_records = _parse_qrels_tsv(qrels_path) if qrels_url else []
    corpus_records = _load_miracl_corpus_from_hf(lang, base, token)

    corpus = parse_corpus_records(corpus_records)
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def _call_load_dataset(
    load_dataset: Any,
    name: str,
    config: str,
    base_kwargs: dict[str, object],
) -> Any:
    try:
        return load_dataset(name, config, **base_kwargs)
    except TypeError as exc:
        if "token" in str(exc) and "token" in base_kwargs:
            kwargs = dict(base_kwargs)
            token = kwargs.pop("token", None)
            if token is not None:
                kwargs["use_auth_token"] = token
            return load_dataset(name, config, **kwargs)
        raise


def _load_from_hf(data_path: Path | None) -> RetrievalDataset:
    load_dataset = require_load_dataset()
    datasets_module = importlib.import_module("datasets")
    get_configs = getattr(datasets_module, "get_dataset_config_names", None)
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
    config_candidates: list[str] = []
    if get_configs:
        try:
            config_candidates = get_configs("miracl/miracl")
        except Exception:
            config_candidates = []
        if not config_candidates:
            try:
                config_candidates = get_configs("miracl")
            except Exception:
                config_candidates = []
    if not config_candidates:
        config_candidates = ["zh", "zh-cn", "zh_CN", "zh-Hans"]
    if "zh" in config_candidates:
        config_candidates = ["zh"] + [c for c in config_candidates if c != "zh"]

    for config in config_candidates:
        try:
            dataset = _call_load_dataset(load_dataset, "miracl/miracl", config, base_kwargs)
            break
        except Exception as exc:
            last_error = exc
            dataset = None

    if dataset is None:
        message = "Unable to load MIRACL from HuggingFace"
        if last_error:
            message = f"{message}: {last_error}"
        raise RuntimeError(message)

    corpus_split = _pick_split(dataset, ["corpus", "docs", "documents"])
    queries_split = _pick_split(dataset, ["queries", "questions"])
    qrels_split = _pick_split(dataset, ["qrels", "qrel", "relevance"])
    if corpus_split is None or queries_split is None:
        raise RuntimeError("MIRACL dataset missing corpus/queries splits")

    if qrels_split is None:
        raise RuntimeError("MIRACL qrels split missing")

    corpus_records = [dict(item) for item in corpus_split]
    queries_records = [dict(item) for item in queries_split]
    qrels_records = [dict(item) for item in qrels_split]
    corpus = parse_corpus_records(corpus_records)
    corpus_map = {item.doc_id: item.text for item in corpus}
    qrels_map = parse_qrels_records(qrels_records)
    queries = parse_query_records(queries_records, qrels_map, corpus_map)
    return RetrievalDataset(queries=queries, corpus=corpus, qrels=qrels_map)


def load_miracl(data_path: Path | None = None) -> RetrievalDataset:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )
    try:
        return _load_from_hf(data_path)
    except Exception as exc:
        logger.warning("HF MIRACL load failed, trying manual download: %s", exc)
        try:
            return _load_miracl_manual(data_path, token)
        except Exception as manual_exc:
            base = data_path or Path("data/datasets/miracl")
            logger.warning("Manual MIRACL download failed, using local data from %s: %s", base, manual_exc)
            return load_local_dataset(base)
