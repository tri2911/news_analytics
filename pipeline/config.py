"""Centralized configuration: env vars, paths, model names."""
from __future__ import annotations
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"           # intermediate pipeline state (regenerable)
OUTPUT_DIR = ROOT / "output"       # user-facing deliverables
PLOTS_DIR = DATA_DIR / "plots"
QDRANT_PATH = DATA_DIR / "qdrant"
THEMES_PATH = DATA_DIR / "themes.json"
REPORT_PATH = OUTPUT_DIR / "report.md"

for _p in (DATA_DIR, PLOTS_DIR, OUTPUT_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Gemini — accept either name people commonly use
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
# Default model for cheap calls (summarize, outline) — flash is fine here.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
# Writer model used by the section_writer ReAct agent. Flash is fine here
# (the original Pro fallback was a workaround for deepagents-on-Flash issues
# that no longer apply — ReAct calls tools reliably under Flash).
GEMINI_WRITER_MODEL = os.getenv("GEMINI_WRITER_MODEL", "gemini-2.5-flash")

# Serper.dev web search (optional — DuckDuckGo fallback if missing)
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Local embedder — free, 384-dim
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
VECTOR_DIM = 384

COLLECTION = "news"
TOPIC_THRESHOLD = float(os.getenv("TOPIC_THRESHOLD", "0.32"))
