from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ingest_worker.datasets import CorpusItem, RetrievalDataset, load_retrieval_dataset
from ingest_worker.pipelines.chunker import ChunkRecord
from ingest_worker.services import milvus_admin
from ingest_worker.services.embedder import embed_texts
from policy_rag_shared.utils.text import add_cjk_spaces, build_chunk_id, clean_text

logger = logging.getLogger(__name__)

_MAX_CONTENT_BYTES = 8192
_BM25_HEADROOM_BYTES = 128
_MAX_BYTES_ASCII = _MAX_CONTENT_BYTES - _BM25_HEADROOM_BYTES
_MAX_BYTES_CJK = int(_MAX_BYTES_ASCII * 0.75)
_LOG_EVERY = 500
_BOUNDARY_CHARS = {"\n", ".", "!", "?", ";", ":", ",", " "}
_BOUNDARY_CODEPOINTS = {
    0x3002,  # CJK full stop
    0xFF01,  # CJK exclamation
    0xFF1F,  # CJK question
    0xFF1B,  # CJK semicolon
    0xFF1A,  # CJK colon
    0xFF0C,  # CJK comma
}


@dataclass
class IngestStats:
    total: int
    inserted: int


def _contains_cjk(text: str) -> bool:
    return any(0x4E00 <= ord(ch) <= 0x9FFF for ch in text)


def _max_bytes_for_text(text: str) -> int:
    return _MAX_BYTES_CJK if _contains_cjk(text) else _MAX_BYTES_ASCII


def _is_boundary_char(ch: str) -> bool:
    if ch in _BOUNDARY_CHARS:
        return True
    return ord(ch) in _BOUNDARY_CODEPOINTS


def _split_text(text: str, max_bytes: int | None = None) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    if max_bytes is None:
        max_bytes = _max_bytes_for_text(text)
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    parts: list[str] = []
    start = 0
    current_bytes = 0
    last_boundary: int | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        current_bytes += len(ch.encode("utf-8"))
        if _is_boundary_char(ch):
            last_boundary = i + 1
        if current_bytes > max_bytes:
            cut = last_boundary if last_boundary and last_boundary > start else i
            part = text[start:cut].strip()
            if part:
                parts.append(part)
            start = cut
            current_bytes = 0
            last_boundary = None
            i = start
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _build_chunk(
    dataset: str,
    item: CorpusItem,
    para_id: int,
    text: str,
    split: str,
    retrieval_mode: str,
) -> ChunkRecord:
    page = 1
    anchor = f"p{page} ¶{para_id}"
    retrieval_text = f"{anchor}\n{text}".strip()
    llm_text = text
    metadata = dict(item.metadata or {})
    metadata.update(
        {
            "source": f"dataset:{dataset}",
            "split": split,
            "retrieval_mode": retrieval_mode,
            "title": item.title or "",
            "section_path": [item.title] if item.title else [],
            "doc_id": item.doc_id,
            "page": page,
            "para_id": para_id,
            "llm_text": llm_text,
            "anchor": anchor,
            "retrieval_text": retrieval_text,
            "bm25_text": add_cjk_spaces(retrieval_text),
            "passage_id": item.passage_id,
        }
    )
    return ChunkRecord(
        chunk_id=build_chunk_id(item.doc_id, page, para_id),
        doc_id=item.doc_id,
        page=page,
        para_id=para_id,
        title=item.title or "",
        section_path=[item.title] if item.title else [],
        retrieval_text=retrieval_text,
        llm_text=llm_text,
        metadata=metadata,
        bbox=None,
    )


def _iter_chunks(
    dataset: str,
    corpus: Iterable[CorpusItem],
    split: str,
    retrieval_mode: str,
    batch_size: int = 32,
    log_every: int = _LOG_EVERY,
) -> Iterable[ChunkRecord]:
    buffer: list[ChunkRecord] = []
    texts: list[str] = []
    processed = 0
    for item in corpus:
        parts = _split_text(item.text)
        for idx, part in enumerate(parts, start=1):
            chunk = _build_chunk(dataset, item, idx, part, split, retrieval_mode)
            buffer.append(chunk)
            texts.append(chunk.retrieval_text)
            if len(buffer) >= batch_size:
                embeddings = embed_texts(texts)
                for record, vector in zip(buffer, embeddings):
                    record.dense_vector = vector
                    yield record
                processed += len(buffer)
                if log_every and processed % log_every == 0:
                    logger.info("Embedded chunks=%s", processed)
                buffer = []
                texts = []
    if buffer:
        embeddings = embed_texts(texts)
        for record, vector in zip(buffer, embeddings):
            record.dense_vector = vector
            yield record
        processed += len(buffer)
        if log_every and processed % log_every == 0:
            logger.info("Embedded chunks=%s", processed)


def ingest_dataset_corpus(
    dataset: str,
    collection: str,
    data_path: Path | None = None,
    retrieval_mode: str = "candidates",
    split: str = "dev",
    seed: int = 42,
    max_corpus: int | None = None,
    limit_corpus: int | None = None,
) -> IngestStats:
    logger.info("Loading dataset %s", dataset)
    if data_path:
        data_path.mkdir(parents=True, exist_ok=True)
    data: RetrievalDataset = load_retrieval_dataset(
        dataset,
        data_path=data_path,
        retrieval_mode=retrieval_mode,
        split=split,
    )
    corpus = data.corpus
    if max_corpus is None and limit_corpus is not None:
        max_corpus = limit_corpus
    if max_corpus:
        sorted_corpus = sorted(corpus, key=lambda item: str(item.doc_id))
        rng = random.Random(seed)
        rng.shuffle(sorted_corpus)
        corpus = sorted_corpus[:max_corpus]
    logger.info("Corpus size=%s", len(corpus))
    if dataset.lower() == "lecardv2":
        if retrieval_mode == "ranking_pool":
            logger.warning("LeCaRDv2 ranking_pool mode is not standard retrieval")
        if retrieval_mode == "candidates" and max_corpus and max_corpus < 50000:
            logger.warning("LeCaRDv2 candidates truncated to %s (<50000)", max_corpus)
    if dataset.lower() == "duretrieval":
        if max_corpus and max_corpus < 100000:
            logger.warning("DuRetrieval corpus truncated to %s (<100000)", max_corpus)
    if not corpus:
        return IngestStats(total=0, inserted=0)

    milvus_admin.ensure_collection_exists(collection)
    inserted = 0

    def _chunk_stream() -> Iterable[ChunkRecord]:
        nonlocal inserted
        for record in _iter_chunks(dataset, corpus, split, retrieval_mode):
            inserted += 1
            yield record

    milvus_admin.upsert_chunks(_chunk_stream(), collection=collection)
    return IngestStats(total=len(corpus), inserted=inserted)
