from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from policy_rag_shared.schemas import BBox

logger = logging.getLogger(__name__)


@dataclass
class ParsedElement:
    type: str
    page: int
    text: str
    bbox: BBox | None
    html: str | None
    image_bytes: bytes | None
    page_width: float | None
    page_height: float | None


def _bbox_from_coords(coords: Any) -> BBox | None:
    if not coords:
        return None
    try:
        points = coords.points  # type: ignore[attr-defined]
    except Exception:
        points = coords.get("points") if isinstance(coords, dict) else None
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))


def _get_meta_value(meta: Any, key: str) -> Any:
    if meta is None:
        return None
    if isinstance(meta, dict):
        return meta.get(key)
    return getattr(meta, key, None)


def _decode_base64(data: str | None) -> bytes | None:
    if not data:
        return None
    try:
        return base64.b64decode(data)
    except Exception:
        return None


def _normalize_detr_processor_dict(image_processor_dict: dict[str, Any]) -> dict[str, Any]:
    size = image_processor_dict.get("size")
    max_size = image_processor_dict.get("max_size")
    if isinstance(size, int) and isinstance(max_size, int):
        updated = dict(image_processor_dict)
        updated["size"] = {"shortest_edge": size, "longest_edge": max_size}
        updated.pop("max_size", None)
        return updated
    return image_processor_dict


def _patch_transformers_detr_image_processor() -> None:
    try:
        from transformers import DetrImageProcessor
    except Exception:
        return
    if getattr(DetrImageProcessor, "_policy_rag_patch_applied", False):
        return
    original = DetrImageProcessor.get_image_processor_dict

    @classmethod
    def _patched(cls, pretrained_model_name_or_path: str, **kwargs: Any):
        image_processor_dict, remaining = original(pretrained_model_name_or_path, **kwargs)
        if isinstance(image_processor_dict, dict):
            image_processor_dict = _normalize_detr_processor_dict(image_processor_dict)
        return image_processor_dict, remaining

    DetrImageProcessor.get_image_processor_dict = _patched  # type: ignore[assignment]
    DetrImageProcessor._policy_rag_patch_applied = True


def parse_pdf(path: str) -> list[ParsedElement]:
    """Parse PDF with unstructured partition_pdf and normalize elements."""
    try:
        from unstructured.partition.pdf import partition_pdf
    except Exception as exc:  # pragma: no cover - import guard
        logger.error("Failed to import unstructured: %s", exc)
        raise

    _patch_transformers_detr_image_processor()

    elements = partition_pdf(
        filename=path,
        strategy="hi_res",
        infer_table_structure=True,
        languages=["chi_sim"],
        extract_images_in_pdf=True,
        extract_image_block_types=["Table", "Image"],
        extract_image_block_to_payload=True,
    )

    parsed: list[ParsedElement] = []
    for el in elements:
        meta = getattr(el, "metadata", None)
        page = _get_meta_value(meta, "page_number") or 1
        element_type = getattr(el, "category", None) or getattr(el, "type", None) or el.__class__.__name__
        element_type = str(element_type)

        text = getattr(el, "text", None) or ""
        html = _get_meta_value(meta, "text_as_html")
        coords = _get_meta_value(meta, "coordinates")
        bbox = _bbox_from_coords(coords)

        image_b64 = _get_meta_value(meta, "image_base64")
        image_bytes = _decode_base64(image_b64)
        if image_bytes is None:
            image_path = _get_meta_value(meta, "image_path")
            if image_path:
                try:
                    image_bytes = Path(str(image_path)).read_bytes()
                except Exception:
                    image_bytes = None

        page_width = _get_meta_value(meta, "page_width")
        page_height = _get_meta_value(meta, "page_height")

        parsed.append(
            ParsedElement(
                type=element_type,
                page=int(page),
                text=text or "",
                bbox=bbox,
                html=html,
                image_bytes=image_bytes,
                page_width=float(page_width) if page_width else None,
                page_height=float(page_height) if page_height else None,
            )
        )

    return parsed
