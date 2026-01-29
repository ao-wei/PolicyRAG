from __future__ import annotations

import logging
from typing import Iterable

from pymilvus import MilvusClient

from ingest_worker.pipelines.chunker import ChunkRecord
from policy_rag_shared.config import settings
from policy_rag_shared.milvus_schema import drop_collection, ensure_collection

logger = logging.getLogger(__name__)

_CLIENT: MilvusClient | None = None
_MAX_CONTENT_BYTES = 8192


def _get_client() -> MilvusClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = MilvusClient(uri=settings.MILVUS_URI)
    return _CLIENT


def _truncate_content(text: str, chunk_id: str | None = None) -> str:
    if not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= _MAX_CONTENT_BYTES:
        return text
    if chunk_id:
        logger.warning("Content too long for %s, truncating to %s bytes", chunk_id, _MAX_CONTENT_BYTES)
    else:
        logger.warning("Content too long, truncating to %s bytes", _MAX_CONTENT_BYTES)
    marker = "\n...[truncated]...\n"
    marker_bytes = marker.encode("utf-8")
    head_bytes = int((_MAX_CONTENT_BYTES - len(marker_bytes)) * 0.6)
    tail_bytes = _MAX_CONTENT_BYTES - len(marker_bytes) - head_bytes
    head = encoded[:head_bytes].decode("utf-8", errors="ignore")
    tail = encoded[-tail_bytes:].decode("utf-8", errors="ignore") if tail_bytes > 0 else ""
    return f"{head}{marker}{tail}"


def ensure_collection_exists(collection: str) -> None:
    client = _get_client()
    ensure_collection(client, collection, dim=1024)


def rebuild_collection(collection: str | None = None) -> None:
    client = _get_client()
    target = collection or settings.MILVUS_COLLECTION
    drop_collection(client, target)
    ensure_collection(client, target, dim=1024)


def upsert_chunks(chunks: Iterable[ChunkRecord], collection: str | None = None) -> None:
    client = _get_client()
    target = collection or settings.MILVUS_COLLECTION
    batch: list[dict] = []
    inserted = 0
    failed = 0
    for chunk in chunks:
        try:
            if chunk.dense_vector is None:
                failed += 1
                continue
            bm25_text = None
            if isinstance(chunk.metadata, dict):
                bm25_text = chunk.metadata.get("bm25_text")
            content = _truncate_content(bm25_text or chunk.retrieval_text, chunk.chunk_id)
            batch.append(
                {
                    "id": chunk.chunk_id,
                    "content": content,
                    "dense_vector": chunk.dense_vector,
                    "metadata": chunk.metadata,
                }
            )
        except Exception:
            failed += 1
        if len(batch) >= 200:
            try:
                client.insert(collection_name=target, data=batch)
                inserted += len(batch)
            except Exception as exc:
                logger.error("Milvus insert failed: %s", exc)
                failed += len(batch)
            batch = []
    if batch:
        try:
            client.insert(collection_name=target, data=batch)
            inserted += len(batch)
        except Exception as exc:
            logger.error("Milvus insert failed: %s", exc)
            failed += len(batch)

    try:
        client.flush(collection_name=target)
    except Exception as exc:
        logger.warning("Milvus flush failed: %s", exc)

    logger.info("Inserted chunks=%s failed=%s", inserted, failed)
