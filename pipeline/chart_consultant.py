"""For each report section, ask Gemini whether a chart would strengthen the
narrative — and if so, what chart and what data.

Strict rule: only chart data that appears in the section text (or its cited
articles). The model is forbidden from inventing numbers.

Output:
  data/chart_specs.json   one entry per section with either a chart spec or
                          a reason why no chart applies.
"""
from __future__ import annotations
import json
import re
from typing import Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import get_llm
from .config import DATA_DIR


CHART_SPECS_PATH = DATA_DIR / "chart_specs.json"


SYSTEM = """You are a financial data visualization expert. Given a research
report section, decide whether a single chart would strengthen the narrative.

A chart earns its place ONLY when ALL of these are true:
- The section explicitly contains >= 2 quantitative data points
- Those data points share a comparable scale and axis
- A visual representation adds clarity that prose alone cannot

You are forbidden from inventing data. If the numbers needed for a chart
aren't explicitly written in the section, return no chart.

Return ONLY valid JSON matching one of these two shapes (no code fences):

  No chart:
    {"chart": null, "reason": "<short reason, e.g. 'no quantitative comparison'>"}

  Chart:
    {
      "chart": {
        "type": "bar" | "line",
        "title": "<chart title (max 12 words)>",
        "x_axis": "<x-axis label>",
        "y_axis": "<y-axis label with units, e.g. '% change' or 'USD billions'>",
        "data": [{"x": "<label>", "y": <number>}, ...],
        "source": "<short citation like 'reuters.com, 2026-05-10'>",
        "narrative": "<1-2 sentence caption describing what the chart shows>"
      }
    }

Rules:
- Use "bar" for category comparisons (companies, sectors, scenarios).
- Use "line" for time series (chronological points on the x-axis).
- Every y-value MUST be a number drawn verbatim from the section.
- Maximum ONE chart per section.
- Keep the title focused; the narrative caption is where you explain context.

The `source` field MUST be the actual news outlet that reported the data
(e.g. "Bloomberg", "Reuters", "Yahoo Finance", "Investing.com", "Wall Street
Journal"). It MUST NOT be a tool name like "web_search", "qdrant_rag_search",
or "Google Search" — those describe how the info was found, not who reported
it. If the section explicitly attributes the figure to a publication, use
that name. Include a date if available: "Bloomberg, 2026-05-11"."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def _extract_json(text: str) -> Dict:
    """Strip code fences and parse JSON. Raises json.JSONDecodeError on bad
    input — caller decides what to do."""
    cleaned = _FENCE_RE.sub("", text.strip())
    return json.loads(cleaned)


def _consult_section(llm, section: Dict) -> Dict:
    user = f"""SECTION TITLE: {section['title']}

SECTION CONTENT:
{section['content']}

Decide whether to chart this section, and return JSON only."""
    try:
        resp = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=user)])
        return _extract_json(resp.content)
    except json.JSONDecodeError as e:
        return {"chart": None, "reason": f"consultant returned invalid JSON: {e}"}
    except Exception as e:
        return {"chart": None, "reason": f"consultant call failed: {e}"}


def consult_all() -> List[Dict]:
    """Walk every section of the latest report, produce chart specs."""
    from .section_writer import REPORT_JSON_PATH
    if not REPORT_JSON_PATH.exists():
        raise RuntimeError(
            f"No report.json at {REPORT_JSON_PATH} — run the write step first."
        )

    report = json.loads(REPORT_JSON_PATH.read_text())
    llm = get_llm(temperature=0.1)  # low temp — we want grounded, repeatable specs

    out: List[Dict] = []
    for section in report["sections"]:
        spec = _consult_section(llm, section)
        out.append({
            "section_id": section["id"],
            "section_title": section["title"],
            "spec": spec,
        })
        if spec.get("chart"):
            n = len(spec["chart"].get("data", []))
            print(f"  section {section['id']} [{section['title'][:50]}]: "
                  f"{spec['chart']['type']} chart ({n} points)")
        else:
            print(f"  section {section['id']} [{section['title'][:50]}]: "
                  f"no chart ({spec.get('reason','')[:60]})")

    CHART_SPECS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"saved -> {CHART_SPECS_PATH}")
    return out


def load_specs() -> List[Dict]:
    if not CHART_SPECS_PATH.exists():
        raise RuntimeError(
            f"No chart_specs.json at {CHART_SPECS_PATH} — run charts step first."
        )
    return json.loads(CHART_SPECS_PATH.read_text())
