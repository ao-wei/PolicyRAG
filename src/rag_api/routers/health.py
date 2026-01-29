from __future__ import annotations

import logging

from fastapi import APIRouter
from pymilvus import MilvusClient

from policy_rag_shared.config import settings
from policy_rag_shared.milvus_schema import count_entities

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
def health() -> dict:
    count = None
    try:
        client = MilvusClient(uri=settings.MILVUS_URI)
        count = count_entities(client, settings.MILVUS_COLLECTION)
    except Exception as exc:
        logger.warning("Milvus health check failed: %s", exc)
    return {"ok": True, "count": count}
