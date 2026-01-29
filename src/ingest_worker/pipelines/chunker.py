from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from ingest_worker.pipelines.formula_ocr import (
    attach_formula_to_nearest_chunk,
    is_formula_candidate,
    qc_confidence,
    run_pix2tex,
)
from ingest_worker.pipelines.parse_pdf import ParsedElement
from ingest_worker.pipelines.table_ocr import linearize_table, run_pix2text_table
from policy_rag_shared import constants
from policy_rag_shared.schemas import BBox
from policy_rag_shared.utils.text import (
    add_cjk_spaces,
    build_chunk_id,
    clean_text,
    normalize_paragraphs,
    split_to_paragraphs,
)

logger = logging.getLogger(__name__)


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    page: int
    para_id: int
    title: str
    section_path: list[str]
    retrieval_text: str
    llm_text: str
    metadata: dict
    bbox: BBox | None
    dense_vector: list[float] | None = None


def _merge_bbox(current: BBox | None, new: BBox | None) -> BBox | None:
    if current is None:
        return new
    if new is None:
        return current
    return BBox(
        x0=min(current.x0, new.x0),
        y0=min(current.y0, new.y0),
        x1=max(current.x1, new.x1),
        y1=max(current.y1, new.y1),
    )


def _element_type(el: ParsedElement) -> str:
    return el.type.lower()


def _flush_text_buffer(
    buffer: list[str],
    page: int,
    title: str,
    section_path: list[str],
    bbox: BBox | None,
    chunks: list[ChunkRecord],
    doc_id: str,
) -> None:
    if not buffer:
        return
    paragraphs = normalize_paragraphs(buffer, constants.CHUNK_MIN_CHARS, constants.CHUNK_MAX_CHARS)
    for para in paragraphs:
        chunks.append(
            ChunkRecord(
                chunk_id="",
                doc_id=doc_id,
                page=page,
                para_id=0,
                title=title,
                section_path=section_path.copy(),
                retrieval_text=para,
                llm_text=para,
                metadata={"source": "text", "title": title, "section_path": section_path.copy()},
                bbox=bbox,
            )
        )
    buffer.clear()


def chunk_elements(elements: Iterable[ParsedElement], doc_id: str) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    buffer: list[str] = []
    buffer_bbox: BBox | None = None
    current_page = 1
    title = ""
    section_path: list[str] = []
    formula_candidates: dict[int, list[ParsedElement]] = {}

    for el in elements:
        if el.page != current_page:
            _flush_text_buffer(buffer, current_page, title, section_path, buffer_bbox, chunks, doc_id)
            buffer_bbox = None
            current_page = el.page

        el_type = _element_type(el)

        if el_type == "title":
            _flush_text_buffer(buffer, current_page, title, section_path, buffer_bbox, chunks, doc_id)
            buffer_bbox = None
            title_text = clean_text(el.text)
            if title_text:
                section_path.append(title_text)
                title = title_text
            continue

        if el_type == "table":
            _flush_text_buffer(buffer, current_page, title, section_path, buffer_bbox, chunks, doc_id)
            buffer_bbox = None
            table_md = run_pix2text_table(el.image_bytes or b"") if el.image_bytes else clean_text(el.text)
            if not table_md:
                table_md = clean_text(el.text)
            llm_text = table_md
            linearized = linearize_table(table_md)
            retrieval_text = "\n\n".join([t for t in [linearized, table_md] if t])
            chunks.append(
                ChunkRecord(
                    chunk_id="",
                    doc_id=doc_id,
                    page=current_page,
                    para_id=0,
                    title=title,
                    section_path=section_path.copy(),
                    retrieval_text=retrieval_text,
                    llm_text=llm_text,
                    metadata={"source": "table", "title": title, "section_path": section_path.copy()},
                    bbox=el.bbox,
                )
            )
            continue

        if el_type == "image":
            _flush_text_buffer(buffer, current_page, title, section_path, buffer_bbox, chunks, doc_id)
            buffer_bbox = None
            formula_candidates.setdefault(current_page, []).append(el)
            continue

        text = clean_text(el.text)
        if not text:
            continue
        buffer.extend(split_to_paragraphs(text))
        buffer_bbox = _merge_bbox(buffer_bbox, el.bbox)

    _flush_text_buffer(buffer, current_page, title, section_path, buffer_bbox, chunks, doc_id)

    # Attach formulae after text chunks are built
    for page, images in formula_candidates.items():
        page_chunks = [chunk for chunk in chunks if chunk.page == page]
        for img in images:
            if not img.image_bytes or not img.bbox or not img.page_width or not img.page_height:
                continue
            if not is_formula_candidate(img.bbox, img.page_width, img.page_height):
                continue
            latex = run_pix2tex(img.image_bytes)
            if not latex:
                continue
            confidence = "low"
            try:
                alt = run_pix2text_table(img.image_bytes)
                confidence = qc_confidence(latex, alt)
            except Exception:
                confidence = "low"
            attach_formula_to_nearest_chunk(page_chunks, img.bbox, latex, confidence)

    # Assign para_id and chunk_id, add anchors
    by_page: dict[int, list[ChunkRecord]] = {}
    for chunk in chunks:
        by_page.setdefault(chunk.page, []).append(chunk)

    finalized: list[ChunkRecord] = []
    for page in sorted(by_page.keys()):
        page_chunks = by_page[page]
        for idx, chunk in enumerate(page_chunks, start=1):
            chunk.para_id = idx
            chunk.chunk_id = build_chunk_id(doc_id, page, idx)
            anchor = f"p{page} ¶{idx}"
            chunk.retrieval_text = f"{anchor}\n{chunk.retrieval_text}".strip()
            bm25_text = add_cjk_spaces(chunk.retrieval_text)
            chunk.metadata.update(
                {
                    "doc_id": doc_id,
                    "page": page,
                    "para_id": idx,
                    "llm_text": chunk.llm_text,
                    "anchor": anchor,
                    "retrieval_text": chunk.retrieval_text,
                    "bm25_text": bm25_text,
                }
            )
            finalized.append(chunk)
    return finalized
