from __future__ import annotations

import json
import logging
from typing import Any

from pymilvus import MilvusClient

from policy_rag_shared.config import settings
from policy_rag_shared.utils.text import add_cjk_spaces

logger = logging.getLogger(__name__)

_CLIENT: MilvusClient | None = None
_LOADED = False
_BM25_AVAILABLE: bool | None = None


def _get_client() -> MilvusClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = MilvusClient(uri=settings.MILVUS_URI)
    return _CLIENT


def bm25_available() -> bool | None:
    return _BM25_AVAILABLE


def reset_bm25_available() -> None:
    global _BM25_AVAILABLE
    _BM25_AVAILABLE = None


def _ensure_loaded(client: MilvusClient) -> None:
    global _LOADED
    if _LOADED:
        return
    try:
        client.load_collection(collection_name=settings.MILVUS_COLLECTION)
        _LOADED = True
    except Exception as exc:
        logger.warning("Milvus load_collection failed: %s", exc)


def _is_collection_not_loaded(exc: Exception) -> bool:
    message = str(exc).lower()
    return "collection not loaded" in message


def _coerce_fields(fields: Any) -> dict:
    if isinstance(fields, dict):
        return fields
    if hasattr(fields, "to_dict"):
        return fields.to_dict()
    try:
        return dict(fields)
    except Exception:
        return {}


def _hit_to_tuple(hit: Any) -> tuple[str, float, dict]:
    if isinstance(hit, dict):
        hit_id = hit.get("id") or hit.get("pk") or hit.get("_id")
        score = hit.get("distance") or hit.get("score") or 0.0
        fields = hit.get("entity") or hit.get("fields") or hit
    else:
        hit_id = getattr(hit, "id", None)
        score = getattr(hit, "distance", None) or getattr(hit, "score", None) or 0.0
        fields = getattr(hit, "entity", None) or {}
    fields = _coerce_fields(fields)
    if "content" not in fields and isinstance(fields.get("entity"), dict):
        fields = _coerce_fields(fields.get("entity"))
    return str(hit_id), float(score), fields


def _parse_search_results(results: Any) -> list[tuple[str, float, dict]]:
    if not results:
        return []
    hits = results
    if hasattr(results, "__getitem__"):
        try:
            hits = results[0]
        except Exception:
            hits = results
    parsed: list[tuple[str, float, dict]] = []
    for hit in hits:
        parsed.append(_hit_to_tuple(hit))
    return parsed


def _build_id_filter(ids: list[str]) -> str:
    if not ids:
        return ""
    quoted = ", ".join(json.dumps(item) for item in ids)
    return f"id in [{quoted}]"


def sparse_search(
    query_text: str,
    k: int,
    filter_expr: str | None = None,
) -> list[tuple[str, float, dict]]:
    global _BM25_AVAILABLE
    client = _get_client()
    _ensure_loaded(client)
    try:
        bm25_query = add_cjk_spaces(query_text)
        results = client.search(
            collection_name=settings.MILVUS_COLLECTION,
            data=[bm25_query],
            anns_field="sparse_vector",
            limit=k,
            output_fields=["id", "content", "metadata"],
            filter=filter_expr or "",
            search_params={"metric_type": "BM25", "params": {}},
        )
        _BM25_AVAILABLE = True
        return _parse_search_results(results)
    except Exception as exc:
        if _is_collection_not_loaded(exc):
            logger.warning("Milvus collection not loaded, retrying BM25 load")
            global _LOADED
            _LOADED = False
            _ensure_loaded(client)
            try:
                bm25_query = add_cjk_spaces(query_text)
                results = client.search(
                    collection_name=settings.MILVUS_COLLECTION,
                    data=[bm25_query],
                    anns_field="sparse_vector",
                    limit=k,
                    output_fields=["id", "content", "metadata"],
                    filter=filter_expr or "",
                    search_params={"metric_type": "BM25", "params": {}},
                )
                _BM25_AVAILABLE = True
                return _parse_search_results(results)
            except Exception as retry_exc:
                _BM25_AVAILABLE = False
                logger.warning("BM25 sparse search unavailable after reload: %s", retry_exc)
                return []
        _BM25_AVAILABLE = False
        logger.warning("BM25 sparse search unavailable: %s", exc)
        return []


def dense_search(
    query_vec: list[float],
    k: int,
    filter_expr: str | None = None,
) -> list[tuple[str, float, dict]]:
    client = _get_client()
    _ensure_loaded(client)
    try:
        results = client.search(
            collection_name=settings.MILVUS_COLLECTION,
            data=[query_vec],
            anns_field="dense_vector",
            limit=k,
            output_fields=["id", "content", "metadata"],
            filter=filter_expr or "",
            search_params={"metric_type": "IP", "params": {"nprobe": 10}},
        )
        return _parse_search_results(results)
    except Exception as exc:
        if _is_collection_not_loaded(exc):
            logger.warning("Milvus collection not loaded, retrying dense load")
            global _LOADED
            _LOADED = False
            _ensure_loaded(client)
            try:
                results = client.search(
                    collection_name=settings.MILVUS_COLLECTION,
                    data=[query_vec],
                    anns_field="dense_vector",
                    limit=k,
                    output_fields=["id", "content", "metadata"],
                    filter=filter_expr or "",
                    search_params={"metric_type": "IP", "params": {"nprobe": 10}},
                )
                return _parse_search_results(results)
            except Exception as retry_exc:
                logger.warning("Dense search unavailable after reload: %s", retry_exc)
                return []
        logger.warning("Dense search unavailable: %s", exc)
        return []
