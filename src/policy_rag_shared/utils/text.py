from __future__ import annotations

import re
from typing import Iterable


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = text.replace("\u0000", " ")
    return text.strip()


def normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def split_to_paragraphs(text: str) -> list[str]:
    if not text:
        return []
    parts = re.split(r"\n{2,}", text)
    paragraphs = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        paragraphs.append(part)
    return paragraphs


def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[。！？.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def normalize_paragraphs(
    paragraphs: Iterable[str],
    min_chars: int,
    max_chars: int,
) -> list[str]:
    cleaned: list[str] = []
    for para in paragraphs:
        para = normalize_whitespace(clean_text(para))
        if para:
            cleaned.append(para)

    expanded: list[str] = []
    for para in cleaned:
        if len(para) <= max_chars:
            expanded.append(para)
            continue
        for sent in _split_sentences(para):
            if len(sent) <= max_chars:
                expanded.append(sent)
            else:
                for i in range(0, len(sent), max_chars):
                    expanded.append(sent[i : i + max_chars])

    merged: list[str] = []
    buf = ""
    for para in expanded:
        if not buf:
            buf = para
            continue
        if len(buf) < min_chars and len(buf) + 1 + len(para) <= max_chars:
            buf = f"{buf} {para}"
            continue
        merged.append(buf)
        buf = para
    if buf:
        merged.append(buf)
    return merged


def build_chunk_id(doc_id: str, page: int, para_id: int) -> str:
    return f"{doc_id}_{page}_{para_id}"


def add_cjk_spaces(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"(?<=[\u3400-\u9fff])(?=[\u3400-\u9fff])", " ", text)
