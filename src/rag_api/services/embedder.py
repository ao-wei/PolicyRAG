from __future__ import annotations

from ingest_worker.services.embedder import embed_texts


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    return embed_texts(texts)
