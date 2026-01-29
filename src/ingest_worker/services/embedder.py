from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from policy_rag_shared.config import settings

logger = logging.getLogger(__name__)

_TOKENIZER = None
_MODEL = None
_DEVICE = None


def _get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    if settings.DEVICE == "auto":
        if torch.backends.mps.is_available():
            _DEVICE = torch.device("mps")
        else:
            _DEVICE = torch.device("cpu")
    else:
        _DEVICE = torch.device(settings.DEVICE)
    return _DEVICE


def _load_model() -> tuple[AutoTokenizer, AutoModel, torch.device]:
    global _TOKENIZER, _MODEL
    if _TOKENIZER is None or _MODEL is None:
        logger.info("Loading embedding model: %s", settings.EMBED_MODEL)
        _TOKENIZER = AutoTokenizer.from_pretrained(settings.EMBED_MODEL)
        _MODEL = AutoModel.from_pretrained(settings.EMBED_MODEL)
        _MODEL.eval()
        _MODEL.to(_get_device())
        logger.info("Embedding model ready on %s", _get_device())
    return _TOKENIZER, _MODEL, _get_device()


def _mean_pooling(model_output: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    token_embeddings = model_output
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def _effective_batch_size(batch_size: int, device: torch.device) -> int:
    if device.type == "mps" and batch_size > 8:
        return 8
    return batch_size


def embed_texts(texts: Iterable[str], batch_size: int = 16) -> list[list[float]]:
    tokenizer, model, device = _load_model()
    effective_batch = _effective_batch_size(batch_size, device)
    if effective_batch != batch_size:
        logger.info("MPS detected, reducing embed batch_size=%s->%s", batch_size, effective_batch)
    all_embeddings: list[list[float]] = []
    texts_list = list(texts)
    total = len(texts_list)
    if total == 0:
        return []
    if total >= 1000:
        logger.info("Embedding %s texts (batch_size=%s)", total, batch_size)
    processed = 0
    for i in range(0, len(texts_list), effective_batch):
        batch = texts_list[i : i + effective_batch]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = _mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings = embeddings.cpu().numpy()
        embeddings = _l2_normalize(embeddings)
        all_embeddings.extend(embeddings.tolist())
        processed += len(batch)
        if total >= 1000 and processed % 1000 == 0:
            logger.info("Embedding progress: %s/%s", processed, total)
    return all_embeddings
