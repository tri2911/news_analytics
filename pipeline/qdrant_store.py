"""Persistent Qdrant client + collection helpers.

Uses local file-backed storage so steps can run in separate Python invocations
(ingest → cluster → report) without losing state. Only one process at a time
may hold the path.
"""
from __future__ import annotations
import atexit
from typing import List, Dict
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from .config import QDRANT_PATH, COLLECTION, VECTOR_DIM


_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=str(QDRANT_PATH))
    return _client


@atexit.register
def _close_client() -> None:
    """Close before interpreter teardown so QdrantClient.__del__ doesn't fire
    after sys.meta_path is torn down."""
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
        _client = None


def init_collection() -> None:
    c = get_client()
    existing = {col.name for col in c.get_collections().collections}
    if COLLECTION not in existing:
        c.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )


def reset_collection() -> None:
    c = get_client()
    existing = {col.name for col in c.get_collections().collections}
    if COLLECTION in existing:
        c.delete_collection(COLLECTION)
    init_collection()


def upsert_articles(articles: List[Dict], vecs: np.ndarray) -> None:
    get_client().upsert(
        COLLECTION,
        points=[
            PointStruct(id=a["id"], vector=v.tolist(), payload=a)
            for a, v in zip(articles, vecs)
        ],
    )


def scroll_all(limit: int = 10000):
    pts, _ = get_client().scroll(
        COLLECTION, limit=limit, with_payload=True, with_vectors=True
    )
    return pts


def semantic_search(vec: List[float], k: int = 8):
    return get_client().query_points(
        COLLECTION, query=vec, limit=k, with_payload=True
    ).points
