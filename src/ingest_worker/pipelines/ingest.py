from __future__ import annotations

import logging
from pathlib import Path

from tqdm import tqdm

from ingest_worker.pipelines.chunker import chunk_elements
from ingest_worker.pipelines.parse_pdf import parse_pdf
from ingest_worker.services.embedder import embed_texts
from ingest_worker.services.milvus_admin import rebuild_collection, upsert_chunks
from policy_rag_shared.config import settings
from policy_rag_shared.milvus_schema import ensure_collection
from policy_rag_shared.utils.hash import sha1_10

logger = logging.getLogger(__name__)


def ingest_dir(input_dir: Path, rebuild: bool = False) -> None:
    if rebuild:
        logger.info("Rebuilding collection: %s", settings.MILVUS_COLLECTION)
        rebuild_collection()
    else:
        from pymilvus import MilvusClient

        client = MilvusClient(uri=settings.MILVUS_URI)
        ensure_collection(client, settings.MILVUS_COLLECTION, dim=1024)

    pdfs = [p for p in sorted(input_dir.rglob("*.pdf")) if not p.name.startswith("._")]
    if not pdfs:
        logger.warning("No PDFs found in %s", input_dir)
        return

    for pdf_path in pdfs:
        logger.info("Ingesting %s", pdf_path)
        file_bytes = pdf_path.read_bytes()
        doc_id = sha1_10(file_bytes)

        try:
            elements = parse_pdf(str(pdf_path.resolve()))
        except Exception as exc:
            logger.error("Parse failed for %s: %s", pdf_path, exc)
            continue

        chunks = chunk_elements(elements, doc_id)
        if not chunks:
            logger.warning("No chunks produced for %s", pdf_path)
            continue

        texts = [chunk.retrieval_text for chunk in chunks]
        embeddings = []
        for i in tqdm(range(0, len(texts), 32), desc=f"Embedding {pdf_path.name}"):
            batch = texts[i : i + 32]
            embeddings.extend(embed_texts(batch))

        if len(embeddings) != len(chunks):
            logger.error("Embedding count mismatch for %s", pdf_path)
            continue

        for chunk, vector in zip(chunks, embeddings):
            chunk.dense_vector = vector

        upsert_chunks(chunks)
        logger.info("Finished %s chunks=%s", pdf_path, len(chunks))
