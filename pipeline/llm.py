"""Shared Gemini LLM factory."""
from __future__ import annotations
from langchain_google_genai import ChatGoogleGenerativeAI

from .config import GOOGLE_API_KEY, GEMINI_MODEL


def get_llm(model: str | None = None, temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set. Copy .env.example "
            "to .env and fill it in."
        )
    return ChatGoogleGenerativeAI(
        model=model or GEMINI_MODEL,
        temperature=temperature,
        google_api_key=GOOGLE_API_KEY,
    )
