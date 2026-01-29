from __future__ import annotations

import logging
import re
import unicodedata


_SYNONYMS = {
    "推免": "保研",
    "推荐免试": "保研",
    "免试研究生": "保研",
    "材料清单": "材料",
    "报名材料": "材料",
}

logger = logging.getLogger(__name__)


def normalize_query(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    for src, dst in _SYNONYMS.items():
        text = text.replace(src, dst)
    return text


def rewrite_query(text: str) -> str:
    logger.info("Query rewrite disabled; returning original.")
    return text
