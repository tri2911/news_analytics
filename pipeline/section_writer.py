"""Section-by-section report writer using LangGraph's ReAct agent.

Mirrors the pattern in the reference report_writer_agent.py:
  1. Walk through outline.sections sequentially.
  2. For each section, invoke a ReAct agent with qdrant_rag_search +
     web_search. The agent must call tools to gather facts, then synthesize
     the section body as its final assistant message.
  3. After the body is complete, regenerate the introduction with full-body
     context so the intro accurately previews what was actually written.

Outputs:
  data/report.json   structured (title + per-section content)
  report.md          rendered markdown (final deliverable)
"""
from __future__ import annotations
import json
from datetime import date
from typing import Dict, List

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from .llm import get_llm
from .agent_tools import qdrant_rag_search, get_todays_themes
from .config import REPORT_PATH, DATA_DIR, SERPER_API_KEY, GEMINI_WRITER_MODEL
from .outline_generator import load_outline


REPORT_JSON_PATH = DATA_DIR / "report.json"


SYSTEM_PROMPT_TPL = """You are a senior economic/markets research analyst writing
a focused, data-driven research briefing one section at a time.

TODAY'S DATE: {today}

**Available tools:**
- qdrant_rag_search(query, k=8) — semantic search over today's news corpus.
- web_search(query) — fresh external news via Google.
- get_todays_themes() — full list of clustered themes (rarely needed).

**REQUIRED WORKFLOW for every section:**
1. Call qdrant_rag_search AT LEAST ONCE with a query that targets the
   section's key points. Use the corpus to ground your facts.
2. Call web_search AT LEAST ONCE for the most recent external developments.
3. Synthesize what you learned into the section body, then return that body
   as your final response.

You MUST make tool calls before responding with the final body. A bare
response with no tool calls is a failure — the corpus is RIGHT THERE and
contains the facts you need.

**Output contract:**
- Your FINAL message must contain the section body as GitHub Flavored
  Markdown. The orchestrator reads that final message directly — it is the
  section content.
- Do NOT include the section title (the orchestrator adds it).
- Do NOT prefix with "Here is the section:" or any meta-commentary.

**Anti-hallucination:**
- Every specific claim (numbers, dates, names) must be anchored to a tool
  result. If a number isn't in the corpus or the web search results, write
  "unavailable" rather than guess.

**Citation rule (clickable links, mandatory):**
- After every specific claim, add an inline citation using markdown link
  syntax: `[Publication Name](URL)`.
- Publication Name = the actual news outlet (Reuters, Bloomberg, Yahoo
  Finance, Wall Street Journal, Investing.com, Financial Times, etc.).
- URL = the article URL from the tool result that gave you the fact.
- NEVER cite the tool itself ("web_search", "qdrant_rag_search") — those
  describe how you found the info, not who reported it.
- NEVER fabricate URLs. If the tool result has no URL, cite by publication
  name in plain text (no broken link).
- Examples:
    "The Fed held rates steady [Reuters](https://reuters.com/article-xyz)"
    "Q1 earnings beat by 13% [Investing.com](https://investing.com/news/abc)"
- No end-of-section reference lists.

**Style:**
- **Bold** key numbers, dates, named entities.
- Use tables when comparing 3+ data points.
- Be specific. Use numbers. No hedging."""


def _web_search_tool():
    """Serper.dev (Google Search API) if a key is set, else DuckDuckGo."""
    if SERPER_API_KEY:
        from langchain_community.utilities import GoogleSerperAPIWrapper
        from langchain_core.tools import tool

        wrapper = GoogleSerperAPIWrapper(
            serper_api_key=SERPER_API_KEY, type="news", k=5,
        )

        @tool
        def web_search(query: str) -> str:
            """Search Google News via Serper.dev for the latest external
            developments. Use 1-2 times per section for fresh context not
            yet in the corpus. Returns the top news results."""
            return wrapper.run(query)

        return web_search

    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        print("note: using DuckDuckGo for web search (no SERPER_API_KEY).")
        return DuckDuckGoSearchRun(name="web_search")
    except Exception as e:
        print(f"warning: no web search tool available ({e}).")
        return None


def _build_writer_agent():
    llm = get_llm(model=GEMINI_WRITER_MODEL, temperature=0.2)
    print(f"  writer model: {GEMINI_WRITER_MODEL}")
    tools = [qdrant_rag_search, get_todays_themes]
    ws = _web_search_tool()
    if ws is not None:
        tools.append(ws)
    system_prompt = SYSTEM_PROMPT_TPL.format(today=date.today().isoformat())
    return create_react_agent(llm, tools, prompt=system_prompt)


def _extract_final_text(messages) -> str:
    """Return the last AIMessage text content (the writer's final answer)."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                text = "".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
                if text:
                    return text
    return ""


def _length_for(idx: int, total: int) -> str:
    if idx == 1:
        return "1 medium paragraph or 2 short paragraphs (~120 words)."
    if idx == total:
        return "2 short paragraphs (~180 words). Synthesize, do not summarize."
    return "2-3 focused paragraphs (~250 words)."


_NARRATIVE_INTRO_NOTE = """

**STYLE NOTE — INTRODUCTION:**
Write this section in the voice of a senior financial journalist (FT lede,
WSJ Heard on the Street). Open with a scene-setting hook: a striking
number, a sharp contrast, a vivid moment in the market. Narrative, not
analytical. Avoid templated phrases like "This report will...", "In this
section...", "We will explore...". Show, don't tell — the first sentence
must make the reader want to keep going."""


def _build_section_prompt(section, outline, previous, idx, total):
    prev_ctx = ""
    if previous:
        prev_ctx = "\n\n**PREVIOUS SECTIONS (do not repeat these points):**\n"
        for p in previous:
            prev_ctx += f"\n### {p['title']}\n{p['content'][:1500]}...\n"

    narrative_note = _NARRATIVE_INTRO_NOTE if idx == 1 else ""

    return f"""**REPORT CONTEXT:**
- Title: {outline['title']}
- Angle: {outline['summary_and_angle']}
- Hypothesis: {outline['initial_hypothesis']}

**KEY RESEARCH QUESTIONS:**
{chr(10).join(f"{i+1}. {q}" for i, q in enumerate(outline['key_research_questions']))}
{prev_ctx}

**CURRENT SECTION ({idx}/{total}):**
- ID: {section['id']}
- Title: {section['title']}
- Instructions: {section['instructions']}

**KEY POINTS TO COVER:**
{chr(10).join(f"- {p}" for p in section['key_points_to_cover'])}

**REQUIRED DATA:** {', '.join(section.get('necessary_data', []))}

**LENGTH:** {_length_for(idx, total)}
{narrative_note}

Your steps:
1. Call qdrant_rag_search for queries covering the key points above.
2. Call web_search for the latest external news on this topic.
3. Then respond with the section body as markdown — that final message
   IS the section content the report will use."""


def _build_intro_regen_prompt(intro_sec, outline, completed_body_sections):
    body = "\n\n".join(
        f"### {s['title']}\n{s['content']}" for s in completed_body_sections
    )
    return f"""**REPORT TITLE:** {outline['title']}
**REPORT ANGLE:** {outline['summary_and_angle']}

**FULL COMPLETED BODY (for consistency — do not contradict any of this):**
{body}

**INTRODUCTION SECTION TO REGENERATE:**
- Title: {intro_sec['title']}
- Instructions: {intro_sec['instructions']}
- Key points: {', '.join(intro_sec['key_points_to_cover'])}

The body above already contains the facts. You do NOT need to call tools
for this introduction. Write a polished intro (~120 words).
{_NARRATIVE_INTRO_NOTE}

Preview the findings without spoiling specifics. Use **bold** for key
numbers and named entities. Respond with the intro body as markdown — no
title, no meta-commentary."""


def _dump_trace(result: Dict, section: Dict, idx: int) -> str:
    """Persist full agent trace when extraction comes back empty."""
    messages = result.get("messages", [])
    trace = {
        "section_title": section["title"],
        "section_idx": idx,
        "message_count": len(messages),
        "messages": [
            {
                "type": type(m).__name__,
                "content_excerpt": str(getattr(m, "content", ""))[:800],
                "tool_calls": [
                    {"name": tc.get("name"), "args": tc.get("args")}
                    for tc in (getattr(m, "tool_calls", None) or [])
                ],
            }
            for m in messages
        ],
    }
    path = DATA_DIR / f"debug_section_{idx}.json"
    path.write_text(json.dumps(trace, indent=2, default=str, ensure_ascii=False))
    return str(path)


def _write_one(agent, section, outline, previous, idx, total) -> str:
    print(f"\n--- section {idx}/{total}: {section['title']} ---")
    prompt = _build_section_prompt(section, outline, previous, idx, total)
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    except Exception as e:
        print(f"  !! agent invoke failed: {e}")
        return f"[Failed to generate: {e}]"

    messages = result.get("messages", [])
    tool_call_count = sum(
        len(getattr(m, "tool_calls", None) or []) for m in messages
    )
    print(f"  agent: {len(messages)} msgs, {tool_call_count} tool calls")

    content = _extract_final_text(messages)
    if not content or tool_call_count == 0:
        trace_path = _dump_trace(result, section, idx)
        if not content:
            print(f"  !! empty result — full trace dumped to {trace_path}")
            content = f"[No content returned for: {section['title']}]"
        else:
            print(f"  !! no tool calls — trace dumped to {trace_path}")
    print(f"  ({len(content)} chars)")
    return content


def _regenerate_intro(agent, sections, outline, completed) -> str:
    print("\n--- regenerating intro for consistency ---")
    intro_sec = sections[0]
    prompt = _build_intro_regen_prompt(intro_sec, outline, completed[1:])
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    except Exception as e:
        print(f"  !! intro regen failed: {e}")
        return completed[0]["content"]
    new_intro = _extract_final_text(result.get("messages", []))
    return new_intro or completed[0]["content"]


def _render_markdown(report: Dict) -> str:
    lines = [
        f"# {report['title']}",
        f"_Generated: {report['generated_date']}_",
        "",
        f"_Theme keywords: {', '.join(report.get('theme_keywords', []))}_",
        "",
    ]
    for s in report["sections"]:
        lines.append(f"## {s['title']}")
        lines.append(s["content"])
        lines.append("")
    return "\n".join(lines)


def write_report() -> Dict:
    """Walk the outline, write each section, regenerate intro, save report."""
    outline = load_outline()
    sections = outline["sections"]
    agent = _build_writer_agent()

    report: Dict = {
        "title": outline["title"],
        "generated_date": date.today().isoformat(),
        "theme_id": outline.get("theme_id"),
        "theme_keywords": outline.get("theme_keywords", []),
        "outline": outline,
        "sections": [],
    }

    completed: List[Dict] = []
    for idx, sec in enumerate(sections, 1):
        content = _write_one(agent, sec, outline, completed, idx, len(sections))
        item = {"id": sec["id"], "title": sec["title"], "content": content}
        report["sections"].append(item)
        completed.append(item)

    if len(sections) > 1:
        new_intro = _regenerate_intro(agent, sections, outline, completed)
        report["sections"][0]["content"] = new_intro

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    REPORT_PATH.write_text(_render_markdown(report))
    print(f"\nsaved -> {REPORT_JSON_PATH}")
    print(f"saved -> {REPORT_PATH}")
    return report
