"""URL fetching + extraction via trafilatura, optionally in parallel."""
from __future__ import annotations
from typing import Optional, Dict, List
from datetime import date
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import trafilatura


def fetch_article(url: str) -> Optional[Dict]:
    """Fetch + extract a single URL. Returns None on any failure so the
    batch keeps going."""
    try:
        downloaded = trafilatura.fetch_url(url, no_ssl=True)
        if not downloaded:
            return None
        text = trafilatura.extract(
            downloaded, include_comments=False,
            include_tables=False, favor_recall=True,
        )
        meta = trafilatura.extract_metadata(downloaded)
        if not text:
            return None
        return {
            "title": (meta.title if meta and meta.title else url)[:300],
            "content": text[:5000],
            "date": (meta.date if meta and meta.date else date.today().isoformat())[:10],
            "source": urlparse(url).netloc.replace("www.", ""),
            "url": url,
        }
    except Exception:
        return None


def fetch_many(urls: List[str], max_workers: int = 20) -> List[Dict]:
    """Parallel fetch — returns only successful extractions."""
    out: List[Dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_article, u): u for u in urls}
        for fut in as_completed(futures):
            art = fut.result()
            if art:
                out.append(art)
    return out
