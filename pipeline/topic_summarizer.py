"""For each clustered theme, pull representative articles from Qdrant and ask
Gemini for a narrative TITLE + 2-3 sentence SUMMARY.

Outputs:
  data/themes_summary.json   structured (used by outline + write steps)
  data/themes_summary.md     human-readable digest
  (also prints a compact console display — no sample headlines on terminal)
"""
from __future__ import annotations
import json
import re
from datetime import datetime
from typing import Dict, List, Tuple

from langchain_core.messages import HumanMessage

from .llm import get_llm
from .embeddings import get_embedder
from .qdrant_store import semantic_search
from .clustering import load_themes
from .config import DATA_DIR


THEMES_SUMMARY_JSON = DATA_DIR / "themes_summary.json"
THEMES_SUMMARY_MD = DATA_DIR / "themes_summary.md"


SUMMARY_PROMPT_TPL = """You are a financial news editor. Produce two outputs
for this news theme:

1. TITLE — a sharp, specific 8-12 word headline capturing the narrative angle.
   No quotes, no clickbait, no colons, no terminal punctuation.
2. SUMMARY — 2-3 concise sentences naming the core development, key players
   or markets involved, and why it matters right now. No filler. No hedging.

Format your response EXACTLY as:
TITLE: <title here>
SUMMARY: <summary here>

THEME KEYWORDS: {keywords}

REPRESENTATIVE ARTICLES (date | source — title — snippet):
{articles_block}

Now produce the TITLE and SUMMARY."""


_TITLE_RE = re.compile(r"TITLE:\s*(.+?)(?:\n|$)", re.IGNORECASE)
_SUMMARY_RE = re.compile(r"SUMMARY:\s*(.+)", re.IGNORECASE | re.DOTALL)


def _parse_title_summary(text: str) -> Tuple[str, str]:
    title_m = _TITLE_RE.search(text)
    sum_m = _SUMMARY_RE.search(text)
    title = title_m.group(1).strip() if title_m else ""
    summary = sum_m.group(1).strip() if sum_m else ""
    # Fallback if the model didn't follow the format: use raw text as summary
    if not title and not summary:
        return "[untitled]", text.strip()
    return title or "[untitled]", summary or "[no summary]"


def _build_articles_block(articles: List[Dict]) -> str:
    return "\n".join(
        f"- [{a['date']} | {a['source']}] {a['title']}\n    {a['content_snippet']}"
        for a in articles
    )


def _representative_articles(keywords: List[str], k: int) -> List[Dict]:
    """Pull k articles via Qdrant semantic search using the theme's keywords."""
    query = ", ".join(keywords[:5])
    vec = get_embedder().encode([query], normalize_embeddings=True)[0].tolist()
    hits = semantic_search(vec, k=k)
    return [
        {
            "title": h.payload.get("title", "")[:300],
            "source": h.payload.get("source", "?"),
            "date": h.payload.get("date", "?"),
            "url": h.payload.get("url", ""),
            "content_snippet": (h.payload.get("content", "") or "")[:280],
        }
        for h in hits
    ]


def _render_console(theme_data: Dict, total: int) -> None:
    """Compact terminal display — title + summary only, no sample headlines."""
    rank = theme_data["rank"]
    title = theme_data.get("title") or ", ".join(theme_data["keywords"][:5])
    print(f"\n[#{rank}/{total}] {theme_data['count']} articles · {title}")
    print(f"   {theme_data['summary']}")


def _render_markdown(payload: Dict) -> str:
    lines = [f"# Themes of the day — {payload['generated_at'][:10]}", ""]
    for t in payload["themes"]:
        title = t.get("title") or ", ".join(t["keywords"][:5])
        lines.append(f"## #{t['rank']}. {title} ({t['count']} articles)")
        lines.append(f"_Keywords: {', '.join(t['keywords'][:5])}_")
        lines.append("")
        lines.append(t["summary"])
        lines.append("")
        lines.append("**Representative articles:**")
        for a in t["representative_articles"][:5]:
            url = a["url"] or "n/a"
            lines.append(f"- [{a['date']} | {a['source']}] [{a['title']}]({url})")
        lines.append("")
    return "\n".join(lines)


def summarize_themes(top_n: int = 8, articles_per_theme: int = 5) -> Dict:
    """Generate per-theme summaries. Writes themes_summary.{json,md}."""
    data = load_themes()
    themes = data["themes"][:top_n]
    if not themes:
        raise RuntimeError("No themes found — run the cluster step first.")

    llm = get_llm(temperature=0.3)
    results: List[Dict] = []

    for rank, theme in enumerate(themes, 1):
        articles = _representative_articles(theme["keywords"], k=articles_per_theme)
        prompt = SUMMARY_PROMPT_TPL.format(
            keywords=", ".join(theme["keywords"]),
            articles_block=_build_articles_block(articles),
        )
        try:
            raw = llm.invoke([HumanMessage(content=prompt)]).content.strip()
            title, summary = _parse_title_summary(raw)
        except Exception as e:
            print(f"  ! LLM call failed for theme #{rank}: {e}")
            title, summary = "[untitled]", "[summary unavailable]"

        entry = {
            "id": theme["id"],
            "rank": rank,
            "title": title,
            "keywords": theme["keywords"],
            "count": theme["count"],
            "summary": summary,
            "representative_articles": articles,
        }
        results.append(entry)
        _render_console(entry, total=len(themes))

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "themes": results,
    }
    THEMES_SUMMARY_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    THEMES_SUMMARY_MD.write_text(_render_markdown(out))
    print(f"\nsaved -> {THEMES_SUMMARY_JSON}")
    print(f"saved -> {THEMES_SUMMARY_MD}")
    print("\nNext: pick a theme to write about")
    print("  ./run.sh --from outline               # interactive picker")
    print("  ./run.sh --theme N --from outline     # write theme #N directly")
    return out


def load_summaries() -> Dict:
    if not THEMES_SUMMARY_JSON.exists():
        raise RuntimeError(
            f"No themes_summary.json at {THEMES_SUMMARY_JSON} — "
            f"run the summarize step first."
        )
    return json.loads(THEMES_SUMMARY_JSON.read_text())
