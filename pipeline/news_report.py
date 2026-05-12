"""Assemble the final A4 news report as Markdown + HTML + PDF.

Two-part structure:
  Themes of the Day: title + summary for each clustered theme, plus
                     top article links.
  Deep Dive:         full report on the chosen theme, with one chart
                     embedded per section (where the consultant deemed it useful).

The Markdown body passes through `sanitize_citations()` first to strip any
stray tool-name citations like `[web_search]` that slipped past the writer's
prompt rule.

PDF rendering uses headless Chrome (browser-native print-to-PDF) — same
result as opening report.html in a browser and choosing Print → Save as PDF.

Outputs (project root):
  report.md                       portable markdown
  report.html                     styled standalone HTML (A4 print CSS embedded)
  daily_brief_DD.MM.YYYY.pdf      if a Chrome/Chromium binary is available
"""
from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from .config import DATA_DIR, REPORT_PATH
from .topic_summarizer import THEMES_SUMMARY_JSON
from .section_writer import REPORT_JSON_PATH
from .chart_renderer import CHARTS_INDEX_PATH, load_charts


REPORT_HTML_PATH = REPORT_PATH.parent / "report.html"


def _dated_pdf_path() -> Path:
    """daily_brief_DD.MM.YYYY.pdf — matches the user's preferred convention."""
    return REPORT_PATH.parent / f"daily_brief_{date.today().strftime('%d.%m.%Y')}.pdf"


# Strip stray tool-name citations from rendered content. Catches:
#   [web_search]
#   [web_search, 2026-05-12]
#   [web_search](https://...)
# Leaves real publication citations untouched, e.g. [Reuters](https://...).
_TOOL_CITATION_RE = re.compile(
    r" ?\[(?:web_search|qdrant_rag_search|get_todays_themes)\b[^\]]*\]"
    r"(?:\([^)]*\))?"
)


def sanitize_citations(text: str) -> str:
    """Remove `[web_search]` and similar tool-name citations from the content
    the writer agent emitted. Operates on the rendered string only — the raw
    report.json is preserved as the agent's actual output."""
    return _TOOL_CITATION_RE.sub("", text)


# Embedded CSS — newspaper-minimalist, serif body, no decorative boxes
CSS_A4 = """
@page {
    size: A4;
    margin: 2cm 2cm 2cm 2cm;
    @bottom-center {
        content: counter(page) " / " counter(pages);
        font-family: Georgia, serif; font-size: 8pt; color: #999;
    }
}
body {
    font-family: Georgia, 'Times New Roman', serif;
    line-height: 1.45; color: #1f1f1f; font-size: 9.5pt;
    orphans: 3; widows: 3;
}
h1 {
    font-size: 20pt; font-weight: 700; color: #111;
    margin: 0 0 0.25em 0; line-height: 1.15; letter-spacing: -0.3px;
}
.date {
    color: #999; font-size: 8.5pt;
    margin: 0 0 1.6em 0;
    text-transform: uppercase; letter-spacing: 1.4px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
}
h2 {
    font-size: 13.5pt; font-weight: 700; color: #111;
    margin: 1.6em 0 0.4em 0;
    border-bottom: 1px solid #d8d8d8; padding-bottom: 4px;
    page-break-after: avoid;
}
h3 {
    font-size: 11pt; font-weight: 600; color: #2a2a2a;
    margin: 1.1em 0 0.3em 0;
    page-break-after: avoid;
}
/* Themes flow line-by-line — no avoid-inside, so we don't get half-empty pages
   when the next card won't fit. Keep the title with its first line of text. */
.theme {
    margin: 0.8em 0; padding-bottom: 0.7em;
    border-bottom: 1px solid #ececec;
}
.theme:last-of-type { border-bottom: none; }
.theme .title {
    font-weight: 700; color: #111; font-size: 10.5pt; margin-bottom: 2px;
    page-break-after: avoid;
}
.theme .meta {
    font-size: 7.5pt; color: #888; margin: 0 0 5px 0;
    text-transform: uppercase; letter-spacing: 0.4px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
}
.theme ul { margin: 6px 0 0 0; padding-left: 14px; font-size: 8.5pt; color: #555; }
.theme ul li { margin: 2px 0; }
.figure {
    margin: 1.2em 0; text-align: center;
    page-break-inside: avoid;
}
.figure img { max-width: 100%; max-height: 320px; }
.figure .caption {
    font-style: italic; font-size: 8.5pt; color: #666;
    margin: 6px 10px 0 10px; text-align: left;
}
.figure .caption strong { font-style: normal; color: #111; }
.deep-dive { page-break-before: always; }
table { border-collapse: collapse; margin: 0.8em 0; width: 100%; font-size: 9pt; }
th, td { border-bottom: 1px solid #ddd; padding: 5px 8px; text-align: left; }
th { font-weight: 700; color: #111; border-bottom: 2px solid #888; }
strong { color: #111; font-weight: 700; }
a {
    color: #1a4d8d; text-decoration: none;
    border-bottom: 1px dotted #b8c6d8;
}
a:hover { border-bottom: 1px solid #1a4d8d; }
hr { border: none; border-top: 1px solid #d8d8d8; margin: 1.4em 0; }
p { margin: 0.5em 0; }
"""


def _build_themes_section(themes: Dict) -> List[str]:
    lines: List[str] = []
    lines.append("## Themes of the Day")
    lines.append("")
    for t in themes["themes"]:
        title = t.get("title") or ", ".join(t["keywords"][:5])
        kws = ", ".join(t["keywords"][:5])
        lines.append('<div class="theme">')
        lines.append(f'<div class="title">#{t["rank"]} · {title}</div>')
        lines.append(f'<div class="meta">{t["count"]} articles · {kws}</div>')
        lines.append("")
        lines.append(t["summary"])
        lines.append("")
        top = t.get("representative_articles", [])[:3]
        if top:
            lines.append("<ul>")
            for a in top:
                if a.get("url"):
                    lines.append(
                        f'<li><a href="{a["url"]}">{a["title"]}</a> '
                        f'<small>— {a["source"]}, {a["date"]}</small></li>'
                    )
            lines.append("</ul>")
        lines.append("</div>")
        lines.append("")
    return lines


def _build_deepdive_section(report: Dict, charts_by_section: Dict) -> List[str]:
    """Deep dive on the selected theme. Figures are numbered sequentially."""
    lines: List[str] = []
    lines.append('<div class="deep-dive"></div>')
    lines.append("")
    lines.append(f"## Deep Dive: {report['title']}")
    lines.append("")

    fig_num = 0
    for section in report["sections"]:
        lines.append(f"### {section['title']}")
        lines.append("")
        lines.append(sanitize_citations(section["content"]))
        lines.append("")

        c = charts_by_section.get(section["id"])
        if c and c.get("path"):
            fig_num += 1
            rel_path = Path(c["path"]).relative_to(REPORT_PATH.parent)
            caption_body = c.get("narrative", "")
            source = c.get("source", "")
            cap_html = f'<strong>Figure {fig_num}.</strong> {caption_body}'
            if source:
                cap_html += f' <em>Source: {source}.</em>'
            lines.append('<div class="figure">')
            lines.append(f'<img src="{rel_path}" alt="{c.get("title","chart")}" />')
            lines.append(f'<div class="caption">{cap_html}</div>')
            lines.append("</div>")
            lines.append("")
    return lines


def build_markdown(themes: Dict, report: Dict, charts: List[Dict]) -> str:
    """Themes summary followed by the deep dive."""
    charts_by_section = {c["section_id"]: c for c in charts if c.get("path")}
    # Newspaper-style date: "TUESDAY, MAY 12, 2026"
    today = date.today().strftime("%A, %B %d, %Y").upper()

    lines: List[str] = []
    lines.append("# Daily Economic Research Brief")
    lines.append(f'<div class="date">{today}</div>')
    lines.append("")
    lines.extend(_build_themes_section(themes))
    lines.extend(_build_deepdive_section(report, charts_by_section))
    return "\n".join(lines)


def markdown_to_html(md_text: str) -> str:
    import markdown as md
    body_html = md.markdown(
        md_text,
        extensions=["tables", "fenced_code", "attr_list", "md_in_html"],
    )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8" />\n'
        '<title>Daily Economic Research Brief</title>\n'
        f'<style>{CSS_A4}</style>\n'
        '</head>\n<body>\n'
        f'{body_html}\n'
        '</body>\n</html>'
    )


def _find_chrome() -> Optional[str]:
    """Locate a Chrome/Chromium binary for headless print-to-PDF.
    Checks $CHROME_BIN first, then PATH, then macOS app bundle."""
    env_bin = os.getenv("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for name in ("google-chrome", "google-chrome-stable",
                 "chromium", "chromium-browser", "chrome"):
        path = shutil.which(name)
        if path:
            return path
    mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if Path(mac_chrome).exists():
        return mac_chrome
    return None


def render_pdf_chrome(html_path: Path, pdf_path: Path) -> bool:
    """Browser-native print-to-PDF via headless Chrome.
    Mirrors what the user gets from opening report.html in a browser and
    choosing Print → Save as PDF. CSS @page controls the page geometry;
    --no-pdf-header-footer drops Chrome's default URL/date strip."""
    chrome = _find_chrome()
    if chrome is None:
        return False

    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path.resolve()}",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=60, text=True)
        if result.returncode != 0:
            # Older Chrome versions don't accept --headless=new
            cmd[1] = "--headless"
            result = subprocess.run(cmd, capture_output=True, timeout=60, text=True)
        if result.returncode != 0:
            print(f"  ! chrome PDF failed (exit {result.returncode}): "
                  f"{result.stderr[:300]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        print("  ! chrome PDF render timed out after 60s")
        return False
    except Exception as e:
        print(f"  ! chrome PDF render error: {e}")
        return False


def build_news_report() -> Dict:
    """Assemble report.md, report.html, and (best-effort) report.pdf."""
    if not THEMES_SUMMARY_JSON.exists():
        raise RuntimeError("Missing themes_summary.json — run summarize step first.")
    if not REPORT_JSON_PATH.exists():
        raise RuntimeError("Missing report.json — run the write step first.")

    themes = json.loads(THEMES_SUMMARY_JSON.read_text())
    report = json.loads(REPORT_JSON_PATH.read_text())
    charts = load_charts()  # empty list is fine if charts step was skipped

    md_text = build_markdown(themes, report, charts)
    REPORT_PATH.write_text(md_text)
    print(f"saved -> {REPORT_PATH}")

    html_text = markdown_to_html(md_text)
    REPORT_HTML_PATH.write_text(html_text)
    print(f"saved -> {REPORT_HTML_PATH}")

    pdf_path = _dated_pdf_path()
    pdf_ok = render_pdf_chrome(REPORT_HTML_PATH, pdf_path)
    if pdf_ok:
        print(f"saved -> {pdf_path}")
    else:
        if _find_chrome() is None:
            print("(no Chrome/Chromium binary found — install one or set "
                  "CHROME_BIN; or open report.html in a browser → Print → "
                  "Save as PDF)")
        # else: error already printed by render_pdf_chrome

    return {
        "md": str(REPORT_PATH),
        "html": str(REPORT_HTML_PATH),
        "pdf": str(pdf_path) if pdf_ok else None,
    }
