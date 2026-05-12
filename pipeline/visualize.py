"""Plots: 2D cluster scatter, theme-size bar chart, top-keywords panel.

Saved as PNGs under data/plots/. Uses Agg backend so it works headless.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .clustering import load_themes
from .config import PLOTS_DIR


def plot_cluster_scatter():
    data = load_themes()
    proj = np.array(data["proj_2d"])
    topics = np.array(data["topic_assignments"])
    theme_ids = {t["id"] for t in data["themes"]}

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.tab20
    unique = sorted(set(topics))
    for i, tid in enumerate(unique):
        mask = topics == tid
        if tid == -1:
            color, label = "lightgray", "noise"
        else:
            color = cmap(i % 20)
            label = f"theme {tid}" if tid in theme_ids else f"#{tid}"
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   s=14, alpha=0.75, c=[color], label=label,
                   edgecolors="none")
    ax.set_title("News articles — UMAP(2D) colored by HDBSCAN cluster")
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    ax.legend(loc="upper right", fontsize=8, markerscale=2, ncol=2)
    out = PLOTS_DIR / "cluster_scatter.png"
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    print(f"saved -> {out}")


def plot_theme_sizes():
    themes = load_themes()["themes"]
    if not themes:
        print("no themes to plot.")
        return
    names = [f"#{t['id']}: {', '.join(t['keywords'][:3])}" for t in themes]
    counts = [t["count"] for t in themes]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(themes))))
    bars = ax.barh(range(len(themes)), counts, color="steelblue")
    ax.set_yticks(range(len(themes)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("article count")
    ax.set_title("Themes of the day — largest first")
    for bar, c in zip(bars, counts):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                str(c), va="center", fontsize=9)
    out = PLOTS_DIR / "theme_sizes.png"
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    print(f"saved -> {out}")


def make_all():
    plot_cluster_scatter()
    plot_theme_sizes()
