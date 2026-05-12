"""Render chart specs to professional matplotlib PNGs.

Design choices for "professional":
- Restrained palette (1-2 deep colors)
- No chart-junk: top/right spines hidden, light y-gridline only
- Value labels on top of bars / data points
- Source attribution in small italic at the bottom-right
- Reasonable figure size for embedding into A4 reports

Output:
  data/charts/section_<id>.png       per-section image
  data/charts.json                   index: {section_id, path, title, narrative}
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import DATA_DIR, OUTPUT_DIR
from .chart_consultant import load_specs


# PNGs live in output/ next to report.md/html so relative image paths resolve.
# The JSON index stays in data/ since it's intermediate state.
CHARTS_DIR = OUTPUT_DIR / "charts"
CHARTS_INDEX_PATH = DATA_DIR / "charts.json"

PRIMARY = "#2c5f8d"   # deep editorial blue
SECONDARY = "#cf4d3a" # accent (used sparingly)


def _ensure_dirs():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def _style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    # Editorial-style: title left-aligned, no spines, no gridlines, no ticks.
    # Value labels on each data point carry the actual numbers.
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12,
                 color="#111", loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color="#666")
    ax.set_ylabel(ylabel, fontsize=9, color="#666")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors="#666", labelsize=9, length=0)
    ax.grid(False)


def _source_footer(fig, source: str) -> None:
    if source:
        fig.text(0.99, 0.005, f"Source: {source}",
                 ha="right", fontsize=8, style="italic", color="#666")


def _coerce_floats(data: List[Dict]) -> List[Dict]:
    """Strip any non-numeric y values; keep valid (x, y) pairs."""
    cleaned = []
    for d in data:
        try:
            cleaned.append({"x": str(d["x"]), "y": float(d["y"])})
        except (KeyError, ValueError, TypeError):
            continue
    return cleaned


def render_bar(spec: Dict, path: Path) -> None:
    data = _coerce_floats(spec["data"])
    if len(data) < 2:
        raise ValueError("bar chart needs >= 2 valid points")
    labels = [d["x"] for d in data]
    values = [d["y"] for d in data]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, values, color=PRIMARY, edgecolor="white", linewidth=1.2)
    pad = max(abs(min(values)), abs(max(values))) * 0.02 or 0.05
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (pad if v >= 0 else -pad * 2),
                f"{v:g}", ha="center", fontsize=9, color="#1a1a1a")
    _style_axes(ax, spec["title"], spec.get("x_axis", ""), spec.get("y_axis", ""))
    if len(max(labels, key=len)) > 10:
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    _source_footer(fig, spec.get("source", ""))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_line(spec: Dict, path: Path) -> None:
    data = _coerce_floats(spec["data"])
    if len(data) < 2:
        raise ValueError("line chart needs >= 2 valid points")
    xs = [d["x"] for d in data]
    ys = [d["y"] for d in data]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, ys, color=PRIMARY, marker="o", markersize=6,
            linewidth=2.2, markerfacecolor="white", markeredgewidth=2)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:g}", xy=(x, y), xytext=(0, 8),
                    textcoords="offset points", ha="center",
                    fontsize=9, color="#1a1a1a")
    _style_axes(ax, spec["title"], spec.get("x_axis", ""), spec.get("y_axis", ""))
    if len(max(xs, key=len)) > 10:
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    _source_footer(fig, spec.get("source", ""))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


RENDERERS = {"bar": render_bar, "line": render_line}


def render_all() -> List[Dict]:
    """Read chart_specs.json, render every chartable section to PNG, write
    charts.json index for downstream report assembly."""
    _ensure_dirs()
    specs = load_specs()

    index: List[Dict] = []
    for entry in specs:
        sid = entry["section_id"]
        title = entry["section_title"]
        chart = entry["spec"].get("chart")

        if not chart:
            print(f"  section {sid}: skipped (no chart)")
            index.append({"section_id": sid, "section_title": title, "path": None})
            continue

        ctype = chart.get("type")
        renderer = RENDERERS.get(ctype)
        if renderer is None:
            print(f"  section {sid}: unknown chart type '{ctype}' — skipped")
            index.append({"section_id": sid, "section_title": title, "path": None})
            continue

        path = CHARTS_DIR / f"section_{sid}.png"
        try:
            renderer(chart, path)
            print(f"  section {sid}: rendered {ctype} chart -> {path}")
            index.append({
                "section_id": sid,
                "section_title": title,
                "path": str(path),
                "title": chart.get("title", ""),
                "narrative": chart.get("narrative", ""),
                "source": chart.get("source", ""),
            })
        except Exception as e:
            print(f"  section {sid}: render failed ({e})")
            index.append({"section_id": sid, "section_title": title,
                          "path": None, "error": str(e)})

    CHARTS_INDEX_PATH.write_text(json.dumps(index, indent=2, ensure_ascii=False))
    print(f"saved -> {CHARTS_INDEX_PATH}")
    return index


def load_charts() -> List[Dict]:
    if not CHARTS_INDEX_PATH.exists():
        return []
    return json.loads(CHARTS_INDEX_PATH.read_text())
