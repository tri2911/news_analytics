"""Shared sentence-transformer embedder (lazy singleton)."""
from __future__ import annotations
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL_NAME

_model: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model
