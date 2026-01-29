from __future__ import annotations

import logging
from difflib import SequenceMatcher
from typing import Protocol

from policy_rag_shared import constants
from policy_rag_shared.schemas import BBox

logger = logging.getLogger(__name__)

_P2TEX = None
_P2T = None


class ChunkLike(Protocol):
    retrieval_text: str
    llm_text: str
    bbox: BBox | None
    metadata: dict
    page: int


def is_formula_candidate(bbox: BBox, page_w: float, page_h: float) -> bool:
    if not bbox or page_w <= 0 or page_h <= 0:
        return False
    w = max(bbox.x1 - bbox.x0, 1e-6)
    h = max(bbox.y1 - bbox.y0, 1e-6)
    area = w * h
    area_frac = area / (page_w * page_h)
    aspect = w / h
    height_frac = h / page_h

    cx = (bbox.x0 + bbox.x1) / 2.0
    cy = (bbox.y0 + bbox.y1) / 2.0
    center_offset = max(abs(cx - page_w / 2.0) / page_w, abs(cy - page_h / 2.0) / page_h)

    margin = min(bbox.x0, page_w - bbox.x1, bbox.y0, page_h - bbox.y1) / min(page_w, page_h)

    return (
        constants.FORMULA_AREA_FRAC_MIN <= area_frac <= constants.FORMULA_AREA_FRAC_MAX
        and constants.FORMULA_ASPECT_MIN <= aspect <= constants.FORMULA_ASPECT_MAX
        and height_frac <= constants.FORMULA_HEIGHT_FRAC_MAX
        and center_offset <= constants.FORMULA_CENTER_OFFSET_MAX
        and margin >= constants.FORMULA_MARGIN_MIN
    )


def _get_pix2tex():
    global _P2TEX
    if _P2TEX is None:
        try:
            from pix2tex.cli import LatexOCR
        except Exception as exc:  # pragma: no cover - optional
            logger.error("Failed to import pix2tex: %s", exc)
            raise
        _P2TEX = LatexOCR()
    return _P2TEX


def _get_pix2text():
    global _P2T
    if _P2T is None:
        try:
            from pix2text import Pix2Text
        except Exception as exc:  # pragma: no cover - optional
            logger.error("Failed to import pix2text: %s", exc)
            raise
        _P2T = Pix2Text()
    return _P2T


def run_pix2tex(image_bytes: bytes) -> str:
    if not image_bytes:
        return ""
    try:
        model = _get_pix2tex()
        return model(image_bytes) or ""
    except Exception as exc:
        logger.warning("Pix2Tex OCR failed: %s", exc)
        return ""


def qc_confidence(latex_a: str, md_or_latex_b: str) -> str:
    if not latex_a or not md_or_latex_b:
        return "low"
    a = latex_a.strip()
    b = md_or_latex_b.strip()
    ratio = SequenceMatcher(None, a, b).ratio()
    return "high" if ratio >= 0.6 else "low"


def attach_formula_to_nearest_chunk(
    chunks_on_page: list[ChunkLike],
    formula_bbox: BBox,
    latex: str,
    confidence: str,
) -> None:
    if not chunks_on_page or not latex:
        return

    def vertical_distance(chunk: ChunkLike) -> float:
        if not chunk.bbox:
            return float("inf")
        return max(0.0, formula_bbox.y0 - chunk.bbox.y1)

    candidates = [c for c in chunks_on_page if c.bbox]
    if not candidates:
        return

    above = [c for c in candidates if c.bbox and c.bbox.y1 <= formula_bbox.y0]
    if above:
        target = min(above, key=vertical_distance)
    else:
        target = min(candidates, key=vertical_distance)

    formula_block = f"$$\n{latex}\n$$"
    target.retrieval_text = f"{target.retrieval_text}\n\n公式: {formula_block}".strip()
    target.llm_text = f"{target.llm_text}\n\n【公式】 {formula_block}".strip()
    target.metadata.setdefault("formulae", []).append({"latex": latex, "confidence": confidence})
