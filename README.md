# Daily Economic Research Brief

Turn today's economic news into a research-paper-style daily brief automatically.

## The need

Two things you want every morning:

1. **What is the market actually talking about today?** without scanning 200 RSS items by hand.
2. **A deep-research report on the most important theme** with citations, charts, and a clear narrative.

This pipeline does both. It pulls today's economic news, clusters it into themes, lets you pick one, and writes a full briefing (with figures) using LLM (here I use Gemini) + a local vector DB.

An improvement for this repo

## How it works

```
RSS feeds ──► trafilatura ──► sentence-transformers ──► Qdrant
                                                          │
                                                          ▼
                              UMAP → HDBSCAN → c-TF-IDF (BERTopic)
                                                          │
                                                          ▼
                                   N themes of the day  ◄── browse these
                                                          │
                              Gemini summarizes each (title + 2-3 sentences)
                                                          │
                                                          ▼
                                              you pick a theme
                                                          │
                                                          ▼
                                  Gemini drafts a structured outline
                                                          │
                                                          ▼
                              LangGraph ReAct agent writes each section
                              (tools: Qdrant RAG + Serper.dev web search)
                                                          │
                                                          ▼
                          Per-section chart consultant → matplotlib renders
                                                          │
                                                          ▼
                              Markdown + HTML + A4 PDF (headless Chrome)
```

### Key components

| Stage | What happens |
|---|---|
| **ingest** | feedparser pulls RSS; trafilatura optionally extracts full article bodies; MiniLM-L6-v2 embeds; stored in a persistent local Qdrant. |
| **topic filter** | Keep only articles cosine-similar to an "economic news" centroid (anchor phrases for inflation, Fed, equities, etc.). |
| **cluster** | UMAP → HDBSCAN → c-TF-IDF keywords per cluster, orchestrated by BERTopic. |
| **summarize** | One Gemini call per cluster produces a narrative title + a 2-3 sentence editor's summary. |
| **outline** | Gemini Flash produces a JSON outline title, hypothesis, key questions, 5-6 sections each with key points and required data types. |
| **write** | Per-section LangGraph ReAct agent. Each section invocation requires the model to call corpus-search and web-search tools before producing the body. Intro is regenerated last with full-body context for consistency. |
| **charts** | Per-section LLM consultant decides whether a chart strengthens the narrative (and what data); matplotlib renders professional minimalist charts. |
| **render** | Assembles Markdown + HTML + PDF. PDF via headless Chrome `--print-to-pdf` so the result matches a browser's Save-as-PDF. |

## Setup

```bash
# 1. Conda env (one-time)
conda env create -f environment.yml
conda activate news_summary

# 2. Configure secrets
cp .env.example .env       # then edit .env
# Required: GOOGLE_API_KEY        https://aistudio.google.com/apikey
# Optional: SERPER_API_KEY        https://serper.dev (falls back to DuckDuckGo)
# Optional: CHROME_BIN            path to Chrome/Chromium for PDF rendering
```

You also need a Chrome or Chromium binary on `PATH` (for the PDF step). On most Linux/Mac dev machines this is already true. The render step skips PDF if none is found.

## Quick start

```bash
# Phase A discover what's hot today (free, no LLM writing cost)
./run.sh

# Phase B pick a theme + write the briefing
./run.sh --from outline
```

Phase A prints the top 6 themes with titles and one-sentence summaries, then stops. You read them, decide which one matters, and run Phase B. Phase B interactively asks which theme to write about (or pass `--theme N` to skip the picker), then runs outline → write → charts → render.

End result lands in `output/`:
- `output/report.md` markdown
- `output/report.html` styled, A4 print CSS embedded
- `output/daily_brief_DD.MM.YYYY.pdf` final A4 deliverable
- `output/charts/section_N.png` per-section chart images (referenced inline)

## Orchestrator

```
ingest → cluster → visualize → summarize → outline → write → charts → render
```

Every stage is a discrete step you can run, skip, or rerun:

```bash
./run.sh                              # default plan: ingest → ... → summarize
./run.sh --step cluster               # rerun just one step
./run.sh --from outline               # outline → write → charts → render
./run.sh --skip charts --from write   # write + render, no charts
./run.sh --only ingest                # smoke-test feed pulls
./run.sh --theme 3 --from outline     # skip the interactive picker
```

State is persistent between steps:

| Step | Reads | Writes |
|---|---|---|
| ingest | RSS feeds | `data/qdrant/` |
| cluster | Qdrant | `data/themes.json` |
| visualize | themes.json | `data/plots/*.png` |
| summarize | themes.json + Qdrant | `data/themes_summary.{json,md}` |
| outline | themes_summary.json | `data/outline.json` |
| write | outline.json + Qdrant + web | `data/report.json` |
| charts | report.json | `data/chart_specs.json`, `data/charts.json`, `output/charts/*.png` |
| render | everything above | `output/report.md`, `output/report.html`, `output/daily_brief_*.pdf` |

## Tuning

```bash
# Freshness
./run.sh --max-age-days 1            # strict: today + yesterday only (default 3)

# Topic filter (what counts as "economic news")
./run.sh --threshold 0.40            # stricter (default 0.32)

# Clustering
./run.sh --min-cluster-size 5        # fewer, broader themes (default 4)
./run.sh --top-n-themes 4            # display only top 4 (default 6)
./run.sh --cluster-selection eom     # "fewer/larger" clusters (default: leaf)

# Ingestion depth
./run.sh --enrich                    # fetch full article bodies (slower, richer)
```

## Configuration

`.env` keys the pipeline reads:

| Key | Required | Default | Notes |
|---|---|---|---|
| `GOOGLE_API_KEY` | yes | | Google AI Studio key (Gemini). |
| `GEMINI_MODEL` | no | `gemini-2.5-pro` | Light model used for summarize / outline. |
| `GEMINI_WRITER_MODEL` | no | `gemini-2.5-flash` | Used by the ReAct writer agent. Flash is plenty here. |
| `SERPER_API_KEY` | no | | Serper.dev for Google News search. Falls back to DuckDuckGo. |
| `EMBED_MODEL` | no | `all-MiniLM-L6-v2` | Local sentence-transformer. |
| `TOPIC_THRESHOLD` | no | `0.32` | Cosine threshold for the topic filter. |
| `CHROME_BIN` | no | auto-detected | Override the Chrome/Chromium binary for PDF render. |


## Tips

- **First run is slow** `sentence-transformers` downloads MiniLM (~80 MB). Subsequent runs reuse the cache.
- **If clustering returns 0–1 themes**, you probably need looser HDBSCAN: `--min-cluster-size 2 --min-samples 1`. The reverse (too many noisy themes) → bump `--min-cluster-size` or switch `--cluster-selection eom`.
- **Charts only appear** where the consultant finds explicit quantitative claims in the section text. By design fabricating chart data is worse than no chart.
- **`data/debug_section_N.json`** is dropped when a section produces no content. Open it to see the agent's message trace + tool calls.
- **PDF margins are controlled by CSS** in `pipeline/news_report.py` (`@page` block). Chrome's `--print-to-pdf` honors them.
