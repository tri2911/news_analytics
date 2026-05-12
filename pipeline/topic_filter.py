"""Semantic topic filter — anchor texts → centroid → cosine threshold.

Embed N short descriptive phrases of the target topic, average them into a
single centroid, then keep only articles whose embedding has cosine similarity
above the threshold.
"""
from __future__ import annotations
from typing import List, Dict, Tuple
import numpy as np

from .embeddings import get_embedder


ECONOMIC_ANCHORS = [
    "stock market, equities, share prices, indices",
    "Federal Reserve, central banks, monetary policy, interest rates",
    "inflation, consumer prices, CPI, cost of living",
    "GDP, economic growth, recession, business cycle",
    "corporate earnings, quarterly results, revenue and profit",
    "unemployment, jobs report, labor market, wages",
    "trade, tariffs, exports, imports, supply chains",
    "currencies, foreign exchange, dollar, euro, yen",
    "commodities, oil, gas, gold, energy prices",
    "bond yields, credit markets, sovereign debt",
    "mergers and acquisitions, IPO, corporate deals",
    "banking, lending, financial regulation",
    "housing market, real estate prices, mortgages",
    "fiscal policy, government spending, taxes, budget deficit",
]


def topic_centroid(anchor_texts: List[str]) -> np.ndarray:
    """Embed anchors and average → normalized centroid vector."""
    vecs = get_embedder().encode(anchor_texts, normalize_embeddings=True)
    centroid = vecs.mean(axis=0)
    return centroid / np.linalg.norm(centroid)


def filter_by_topic(
    articles: List[Dict],
    embeddings: np.ndarray,
    centroid: np.ndarray,
    threshold: float = 0.32,
) -> Tuple[List[Dict], np.ndarray]:
    """Keep articles with cosine sim ≥ threshold against the centroid.

    Typical thresholds for MiniLM-L6-v2:
      0.25 loose · 0.32 balanced · 0.40 strict
    """
    sims = embeddings @ centroid           # both already normalized
    mask = sims >= threshold
    return [a for a, m in zip(articles, mask) if m], embeddings[mask]
