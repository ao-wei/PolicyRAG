from __future__ import annotations

import logging
from typing import Any

from pymilvus import DataType, MilvusClient

logger = logging.getLogger(__name__)


def _create_index(client: MilvusClient, collection: str, field_name: str, index_type: str, metric_type: str) -> None:
    try:
        from pymilvus.milvus_client.index import IndexParams

        params = IndexParams()
        params.add_index(field_name=field_name, index_type=index_type, metric_type=metric_type)
        client.create_index(collection_name=collection, index_params=params)
    except Exception:
        client.create_index(
            collection_name=collection,
            field_name=field_name,
            index_params={"index_type": index_type, "metric_type": metric_type},
        )


def ensure_collection(client: MilvusClient, collection: str, dim: int = 1024) -> None:
    if client.has_collection(collection):
        return

    base_schema: Any
    sparse_schema: Any

    try:
        from pymilvus import CollectionSchema, FieldSchema, Function, FunctionType

        base_fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=128),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192, enable_analyzer=True),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
            FieldSchema(name="metadata", dtype=DataType.JSON),
        ]
        base_schema = CollectionSchema(
            fields=base_fields,
            description="policy rag chunks",
            enable_dynamic_field=False,
        )

        sparse_fields = base_fields + [FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR)]
        functions = [
            Function(
                name="bm25_fn",
                function_type=FunctionType.BM25,
                input_field_names=["content"],
                output_field_names=["sparse_vector"],
            )
        ]
        sparse_schema = CollectionSchema(
            fields=sparse_fields,
            description="policy rag chunks",
            enable_dynamic_field=False,
            functions=functions,
        )
    except Exception as exc:  # pragma: no cover - fallback for older clients
        logger.warning("Schema object unavailable, fallback to dict schema: %s", exc)
        base_schema = {
            "fields": [
                {"name": "id", "dtype": DataType.VARCHAR, "is_primary": True, "max_length": 128},
                {"name": "content", "dtype": DataType.VARCHAR, "max_length": 8192},
                {"name": "dense_vector", "dtype": DataType.FLOAT_VECTOR, "dim": dim},
                {"name": "metadata", "dtype": DataType.JSON},
            ],
            "description": "policy rag chunks",
            "enable_dynamic_field": False,
        }
        sparse_schema = {
            **base_schema,
            "fields": [
                *base_schema["fields"],
                {"name": "sparse_vector", "dtype": DataType.SPARSE_FLOAT_VECTOR},
            ],
        }
        try:
            from pymilvus import FunctionType  # type: ignore

            sparse_schema["functions"] = [
                {
                    "name": "bm25_fn",
                    "type": FunctionType.BM25,
                    "input_field_names": ["content"],
                    "output_field_names": ["sparse_vector"],
                }
            ]
        except Exception as inner_exc:  # pragma: no cover - optional API
            logger.warning("BM25 function unavailable, fallback to dense-only: %s", inner_exc)
            sparse_schema = base_schema

    try:
        client.create_collection(collection_name=collection, schema=sparse_schema)
        _create_index(client, collection, "dense_vector", "FLAT", "IP")
        has_sparse = False
        if hasattr(sparse_schema, "fields"):
            has_sparse = any(getattr(field, "name", None) == "sparse_vector" for field in sparse_schema.fields)
        elif isinstance(sparse_schema, dict):
            has_sparse = any(field.get("name") == "sparse_vector" for field in sparse_schema.get("fields", []))
        if has_sparse:
            try:
                # TODO: Milvus sparse/BM25 index API shifts between minor versions.
                _create_index(client, collection, "sparse_vector", "SPARSE_INVERTED_INDEX", "BM25")
            except Exception as exc:  # pragma: no cover - optional API
                logger.warning("BM25 sparse index failed, fallback to dense-only: %s", exc)
    except Exception as exc:
        logger.warning("Sparse/BM25 collection creation failed, retrying dense-only: %s", exc)
        if client.has_collection(collection):
            return
        client.create_collection(collection_name=collection, schema=base_schema)
        _create_index(client, collection, "dense_vector", "FLAT", "IP")


def drop_collection(client: MilvusClient, collection: str) -> None:
    if client.has_collection(collection):
        client.drop_collection(collection_name=collection)


def count_entities(client: MilvusClient, collection: str) -> int:
    if not client.has_collection(collection):
        return 0
    stats = client.get_collection_stats(collection_name=collection)
    return int(stats.get("row_count", 0))
