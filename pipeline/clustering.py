"""UMAP + HDBSCAN + c-TF-IDF topic modeling, orchestrated by BERTopic.

Reads vectors back from Qdrant (no re-embedding), runs the clustering pipeline,
and writes a themes.json sidecar so later steps (visualize, report) can read
the results without re-running the clusterer.
"""
from __future__ import annotations
import json
from typing import Dict, List

import numpy as np
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

from .qdrant_store import scroll_all
from .config import THEMES_PATH


def _make_models(min_cluster_size: int, min_samples: int, selection: str, n_articles: int):
    # n_neighbors needs to be < n_articles for UMAP; clamp for small batches
    n_neighbors = max(5, min(15, n_articles // 4))
    umap_model = UMAP(
        n_neighbors=n_neighbors, n_components=5, min_dist=0.0,
        metric="cosine", random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=selection,
        prediction_data=True,
    )
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    return umap_model, hdbscan_model, vectorizer


def run_clustering(
    min_cluster_size: int = 4,
    top_n_themes: int = 6,
    min_samples: int = 2,
    cluster_selection_method: str = "leaf",
) -> Dict:
    """Cluster all articles currently in Qdrant. Writes themes.json."""
    pts = scroll_all()
    if len(pts) < min_cluster_size * 2:
        raise RuntimeError(
            f"Only {len(pts)} articles in Qdrant — need ≥ {min_cluster_size * 2} "
            f"to cluster. Run the ingest step first or lower --min-cluster-size."
        )

    docs = [f"{p.payload.get('title','')}. {p.payload.get('content','')}" for p in pts]
    embeddings = np.array([p.vector for p in pts])

    umap_model, hdbscan_model, vectorizer = _make_models(
        min_cluster_size, min_samples, cluster_selection_method, len(pts),
    )
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)

    info = topic_model.get_topic_info()
    info = info[info["Topic"] != -1].head(top_n_themes)

    themes: List[Dict] = []
    for _, row in info.iterrows():
        tid = int(row["Topic"])
        count = int(row["Count"])
        keywords = [w for w, _ in topic_model.get_topic(tid)[:6]]
        rep_idx = next(i for i, t in enumerate(topics) if t == tid)
        rep = pts[rep_idx].payload
        themes.append({
            "id": tid,
            "count": count,
            "keywords": keywords,
            "title": rep.get("title", ""),
            "source": rep.get("source", ""),
            "url": rep.get("url", ""),
            "date": rep.get("date", ""),
        })

    # Separate 2D projection for plotting — small extra cost, simpler than
    # extracting the intermediate from BERTopic.
    proj_2d = UMAP(
        n_neighbors=15, n_components=2, min_dist=0.1,
        metric="cosine", random_state=42,
    ).fit_transform(embeddings)

    out = {
        "themes": themes,
        "topic_assignments": [int(t) for t in topics],
        "proj_2d": proj_2d.tolist(),
        "article_titles": [p.payload.get("title", "")[:80] for p in pts],
        "noise_count": int(sum(1 for t in topics if t == -1)),
        "total_articles": len(pts),
    }
    THEMES_PATH.write_text(json.dumps(out))
    print(f"Found {len(themes)} themes, {out['noise_count']}/{out['total_articles']} "
          f"noise. Saved -> {THEMES_PATH}")
    return out


def load_themes() -> Dict:
    if not THEMES_PATH.exists():
        raise RuntimeError(
            f"No themes file at {THEMES_PATH} — run the cluster step first."
        )
    return json.loads(THEMES_PATH.read_text())


def themes_as_text(top_n: int = 8) -> str:
    """Human-readable summary, fed to the agent as a tool result."""
    data = load_themes()
    lines = []
    for t in data["themes"][:top_n]:
        lines.append(
            f"THEME {t['id']}  ({t['count']} articles)\n"
            f"  Keywords: {', '.join(t['keywords'])}\n"
            f"  Representative: {t['title']}\n"
            f"  Source: {t['source']}  |  {t['url']}"
        )
    return "\n\n".join(lines) if lines else "No dense clusters found."
