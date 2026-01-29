from __future__ import annotations

import logging
from typing import Iterator

from openai import OpenAI

from policy_rag_shared.config import settings

logger = logging.getLogger(__name__)

_CLIENT: OpenAI | None = None


def _get_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(api_key=settings.DASHSCOPE_API_KEY, base_url=settings.QWEN_BASE_URL)
    return _CLIENT


def _extract_stream_delta(accumulated: str, text: str) -> tuple[str, str]:
    if not text:
        return accumulated, ""
    if accumulated and text.startswith(accumulated):
        delta = text[len(accumulated):]
        return text, delta
    return accumulated + text, text


def stream_chat(messages: list[dict[str, str]]) -> Iterator[str]:
    client = _get_client()
    try:
        stream = client.chat.completions.create(
            model=settings.QWEN_MODEL,
            messages=messages,
            stream=True,
            temperature=0.2,
        )
        accumulated = ""
        for event in stream:
            delta = event.choices[0].delta
            text = getattr(delta, "content", None)
            if text:
                accumulated, chunk = _extract_stream_delta(accumulated, text)
                if chunk:
                    yield chunk
    except Exception as exc:
        logger.error("Qwen stream failed: %s", exc)
        return


def nonstream_chat(messages: list[dict[str, str]]) -> str:
    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=settings.QWEN_MODEL,
            messages=messages,
            stream=False,
            temperature=0.2,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        logger.error("Qwen chat failed: %s", exc)
        return ""
