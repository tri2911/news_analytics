"""LangChain @tool wrappers used by the DeepAgent."""
from __future__ import annotations
from langchain_core.tools import tool

from .embeddings import get_embedder
from .qdrant_store import semantic_search
from .clustering import themes_as_text


@tool
def qdrant_rag_search(query: str, k: int = 8) -> str:
    """Semantic search over the news corpus stored in Qdrant.
    Use this to gather background and prior coverage on a topic.
    Returns the top-k snippets with date, source, and URL."""
    vec = get_embedder().encode([query], normalize_embeddings=True)[0].tolist()
    hits = semantic_search(vec, k=k)
    if not hits:
        return "No matching articles found."
    return "\n\n---\n\n".join(
        f"[{h.payload.get('date','?')} | {h.payload.get('source','?')}] "
        f"{h.payload.get('title','')}\n"
        f"URL: {h.payload.get('url','n/a')}\n"
        f"{h.payload.get('content','')[:500]}"
        for h in hits
    )


@tool
def get_todays_themes(top_n_themes: int = 8) -> str:
    """Return the themes from the latest clustering run: keywords (c-TF-IDF),
    representative headline, and article count per theme.
    Call this FIRST to decide what to write about today."""
    return themes_as_text(top_n=top_n_themes)
