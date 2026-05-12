"""Plan the research report. Given a chosen theme (default: rank 1), call Gemini
to produce a structured outline — title, angle, hypothesis, research questions,
and 5-6 sections each with key points and required data types.

Mirrors the methodology in report_writer_agent.py (idea → outline → writing).

Outputs:
  data/outline.json   structured (consumed by the write step)
"""
from __future__ import annotations
import json
import re
from typing import Dict

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import get_llm
from .topic_summarizer import load_summaries
from .config import DATA_DIR


OUTLINE_PATH = DATA_DIR / "outline.json"


SYSTEM = """You are a senior economic/markets research analyst. Given a news
theme, produce the structured outline for a 3-5 page research briefing.

Return ONLY valid JSON matching this exact schema — no markdown code fences,
no commentary, no preamble:

{
  "title": "<a sharp, specific headline (max 90 chars)>",
  "summary_and_angle": "<2-3 sentences naming the editorial angle: what lens, what argument>",
  "target_audience": "<who reads this — usually institutional investors / economists>",
  "initial_hypothesis": "<one falsifiable claim the report will examine>",
  "key_research_questions": ["q1","q2","q3","q4","q5"],
  "sections": [
    {
      "id": "1",
      "title": "Introduction",
      "instructions": "<what the section must accomplish>",
      "key_points_to_cover": ["...","...","..."],
      "necessary_data": ["corpus context","macro indicators","recent headlines"]
    }
  ]
}

Aim for 5-6 sections total. The typical arc is:
  1. Introduction
  2. Background / Context
  3. Latest Developments
  4. Market & Policy Implications
  5. Outlook / Forecast
  6. Conclusion

Each section's `key_points_to_cover` must list 3-5 specific bullet points the
writer must address. `necessary_data` lists the types of data needed (corpus
search, web search, fundamental, macro, etc.) so the writer knows which tools
to invoke."""


def _extract_json(text: str) -> Dict:
    """Strip code fences if present, then parse JSON."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    return json.loads(text)


def _prompt_for_theme(themes: list) -> int:
    """Interactive picker — displays all themes and reads a 1-based selection."""
    print("\n" + "=" * 72)
    print("Available themes:")
    print("=" * 72)
    for t in themes:
        title = t.get("title") or ", ".join(t["keywords"][:5])
        # First sentence of the summary, trimmed
        first = (t.get("summary") or "").split(". ")[0][:100]
        print(f"\n  [{t['rank']}] {title}  ({t['count']} articles)")
        print(f"        {first}.")
    print("\n" + "=" * 72)
    while True:
        raw = input(f"Pick a theme rank (1-{len(themes)}, or 'q' to quit): ").strip()
        if raw.lower() in ("q", "quit", "exit"):
            raise SystemExit("cancelled by user")
        try:
            n = int(raw)
            if 1 <= n <= len(themes):
                return n
        except ValueError:
            pass
        print(f"  invalid — enter a number from 1 to {len(themes)}")


def generate_outline(theme_rank: int | None = None) -> Dict:
    """Pick the Nth-ranked theme (1-based) and produce an outline JSON.
    If theme_rank is None, prompts interactively."""
    summaries = load_summaries()
    themes = summaries["themes"]
    if theme_rank is None:
        theme_rank = _prompt_for_theme(themes)
    if theme_rank < 1 or theme_rank > len(themes):
        raise SystemExit(
            f"--theme {theme_rank} out of range. Available ranks: 1..{len(themes)}"
        )
    theme = themes[theme_rank - 1]
    print(f"\nWriting about theme #{theme_rank}: "
          f"{theme.get('title') or ', '.join(theme['keywords'][:5])}\n")

    articles_block = "\n".join(
        f"- [{a['date']} | {a['source']}] {a['title']}: {a['content_snippet'][:160]}"
        for a in theme["representative_articles"]
    )

    user = f"""THEME (rank #{theme['rank']}, {theme['count']} articles)
TITLE: {theme.get('title', '')}
KEYWORDS: {', '.join(theme['keywords'])}

EDITOR'S SUMMARY:
{theme['summary']}

REPRESENTATIVE ARTICLES:
{articles_block}

Produce the outline JSON now."""

    llm = get_llm(temperature=0.2)
    resp = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=user)])
    try:
        outline = _extract_json(resp.content)
    except json.JSONDecodeError as e:
        # Save the raw response so the user can inspect
        bad = DATA_DIR / "outline_failed.txt"
        bad.write_text(resp.content)
        raise RuntimeError(
            f"Outline LLM did not return valid JSON ({e}). Raw response saved to {bad}"
        )

    # Stamp the theme provenance onto the outline
    outline["theme_id"] = theme["id"]
    outline["theme_rank"] = theme["rank"]
    outline["theme_title"] = theme.get("title", "")
    outline["theme_keywords"] = theme["keywords"]
    outline["theme_summary"] = theme["summary"]

    OUTLINE_PATH.write_text(json.dumps(outline, indent=2, ensure_ascii=False))

    print(f"\nOutline: {outline['title']}")
    print(f"  Angle: {outline['summary_and_angle']}")
    print(f"  Hypothesis: {outline['initial_hypothesis']}")
    print(f"  Sections ({len(outline['sections'])}):")
    for s in outline["sections"]:
        print(f"    [{s['id']}] {s['title']}")
        for p in s.get("key_points_to_cover", [])[:3]:
            print(f"        · {p}")
    print(f"saved -> {OUTLINE_PATH}")
    return outline


def load_outline() -> Dict:
    if not OUTLINE_PATH.exists():
        raise RuntimeError(
            f"No outline.json at {OUTLINE_PATH} — run the outline step first."
        )
    return json.loads(OUTLINE_PATH.read_text())
