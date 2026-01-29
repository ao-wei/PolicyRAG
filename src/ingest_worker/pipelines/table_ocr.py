from __future__ import annotations

import logging
import re
from io import BytesIO
from typing import Any

logger = logging.getLogger(__name__)

_TABLE_OCR = None


def _get_table_ocr():
    global _TABLE_OCR
    if _TABLE_OCR is None:
        try:
            from pix2text.table_ocr import TableOCR
            from pix2text.text_formula_ocr import TextFormulaOCR
        except Exception as exc:  # pragma: no cover - optional
            logger.error("Failed to import pix2text: %s", exc)
            raise
        text_formula_ocr = TextFormulaOCR.from_config(enable_formula=False)
        _TABLE_OCR = TableOCR.from_config(
            text_ocr=text_formula_ocr.text_ocr,
            spellchecker=text_formula_ocr.spellchecker,
        )
    return _TABLE_OCR


def _prepare_pix2text_input(image_bytes: bytes) -> Any | None:
    if not image_bytes:
        return None
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - optional
        logger.warning("PIL not available for Pix2Text input: %s", exc)
        return None
    try:
        return Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        logger.warning("Failed to decode image bytes for Pix2Text: %s", exc)
        return None


def run_pix2text_table(image_bytes: bytes) -> str:
    if not image_bytes:
        return ""
    try:
        prepared = _prepare_pix2text_input(image_bytes)
        if prepared is None:
            return ""
        model = _get_table_ocr()
        result: Any = model.recognize(
            prepared,
            out_markdown=True,
            out_cells=False,
            out_objects=False,
            out_html=True,
            out_csv=False,
        )
        if isinstance(result, dict):
            table_md = result.get("markdown") or result.get("table_md") or result.get("text") or ""
            if isinstance(table_md, list):
                table_md = table_md[0] if table_md else ""
            return table_md
        if isinstance(result, list):
            joined = "\n".join([item.get("text", "") for item in result if isinstance(item, dict)])
            return joined
        if isinstance(result, str):
            return result
    except Exception as exc:
        logger.warning("Pix2Text table OCR failed: %s", exc)
    return ""


def linearize_table(md_or_text: str) -> str:
    if not md_or_text:
        return ""
    lines = [line.strip() for line in md_or_text.splitlines() if line.strip()]
    rows = []
    for line in lines:
        if set(line) <= {"|", "-", ":"}:
            continue
        if "|" in line:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            rows.append(" | ".join(cell for cell in cells if cell))
        else:
            rows.append(line)
    return re.sub(r"\s+", " ", " ".join(rows)).strip()
