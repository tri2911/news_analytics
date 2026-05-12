"""RSS feed ingestion: pull → embed → topic-filter → upsert into Qdrant."""
from __future__ import annotations
import time
from typing import List, Dict, Optional
from datetime import date, timedelta
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import feedparser

from .embeddings import get_embedder
from .topic_filter import topic_centroid, filter_by_topic, ECONOMIC_ANCHORS
from .fetchers import fetch_article
from .qdrant_store import init_collection, reset_collection, upsert_articles
from .config import TOPIC_THRESHOLD


DEFAULT_FEEDS = [
    # Business / markets
    "https://feeds.bloomberg.com/markets/news.rss",
    "https://www.ft.com/rss/home",
    "https://www.economist.com/finance-and-economics/rss.xml",
    "https://www.economist.com/business/rss.xml",
    "https://feeds.npr.org/1006/rss.xml",
    "https://www.theguardian.com/business/rss",
    "http://feeds.bbci.co.uk/news/business/rss.xml",
    "https://rss.cnn.com/rss/money_news_international.rss",
    # Macro / policy via Google News
    "https://news.google.com/rss/search?q=federal+reserve+interest+rates&hl=en-US",
    "https://news.google.com/rss/search?q=inflation+economy&hl=en-US",
    "https://news.google.com/rss/search?q=stock+market+earnings&hl=en-US",
    "https://news.google.com/rss/search?q=GDP+recession&hl=en-US",
]


def _parse_entry_date(entry) -> Optional[date]:
    """Best-effort: use feedparser's normalized time.struct_time, not the raw
    string. Many feeds use RFC-822 (`Mon, 12 May 2026 ...`) which is unsafe
    to slice. Returns None if no usable date present."""
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if not parsed:
            continue
        try:
            return date.fromtimestamp(time.mktime(parsed))
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def _pull_rss(
    feeds: List[str], max_per_feed: int, max_age_days: int,
) -> List[Dict]:
    today = date.today()
    cutoff = today - timedelta(days=max_age_days)
    articles: List[Dict] = []
    seen: set[str] = set()
    stats = {"seen": 0, "stale": 0, "no_date": 0, "dup": 0}

    for feed_url in feeds:
        try:
            parsed = feedparser.parse(feed_url)
        except Exception as e:
            print(f"  ! feed failed: {feed_url} ({e})")
            continue
        for entry in parsed.entries[:max_per_feed]:
            stats["seen"] += 1
            url = entry.get("link", "")
            if not url:
                continue
            if url in seen:
                stats["dup"] += 1
                continue
            seen.add(url)

            pub_date = _parse_entry_date(entry)
            if pub_date is None:
                stats["no_date"] += 1
                continue
            if pub_date < cutoff:
                stats["stale"] += 1
                continue

            articles.append({
                "title": entry.get("title", "").strip()[:300],
                "content": (entry.get("summary", "") or
                            entry.get("description", ""))[:1500],
                "date": pub_date.isoformat(),
                "source": urlparse(url).netloc.replace("www.", ""),
                "url": url,
            })

    print(
        f"  RSS: kept {len(articles)}/{stats['seen']} entries "
        f"(stale>{max_age_days}d: {stats['stale']}, "
        f"no_date: {stats['no_date']}, dup: {stats['dup']}, "
        f"cutoff: {cutoff.isoformat()})"
    )
    return articles


def _enrich_full_text(articles: List[Dict]) -> None:
    """Replace RSS summary with the full article body. Keep the already-
    validated RSS date — trafilatura's metadata date can point at the
    original (older) publication for republished pieces."""
    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = {pool.submit(fetch_article, a["url"]): a for a in articles}
        for fut in as_completed(futures):
            base = futures[fut]
            full = fut.result()
            if full and full.get("content"):
                base["content"] = full["content"]


def ingest_from_rss(
    feeds: Optional[List[str]] = None,
    enrich_full_text: bool = False,
    max_per_feed: int = 50,
    threshold: Optional[float] = TOPIC_THRESHOLD,
    fresh: bool = True,
    max_age_days: int = 3,
) -> int:
    """Pull RSS, embed, optionally topic-filter, upsert to Qdrant.

    fresh=True wipes the collection first so the corpus reflects today only.
    max_age_days drops anything older than N days (default 3 = today + last
    two days; bumps to ~1 week for slower feeds like the Economist weekly).
    Pass threshold=None to disable the semantic topic filter.
    """
    feeds = feeds or DEFAULT_FEEDS

    if fresh:
        reset_collection()
    else:
        init_collection()

    articles = _pull_rss(feeds, max_per_feed, max_age_days)
    if not articles:
        print("No RSS items collected.")
        return 0

    if enrich_full_text:
        print(f"Enriching {len(articles)} articles with full text...")
        _enrich_full_text(articles)

    for i, a in enumerate(articles):
        a["id"] = i

    texts = [f"{a['title']}\n{a['content']}" for a in articles]
    vecs = get_embedder().encode(
        texts, show_progress_bar=True, normalize_embeddings=True, batch_size=32,
    )

    if threshold is not None:
        centroid = topic_centroid(ECONOMIC_ANCHORS)
        before = len(articles)
        articles, vecs = filter_by_topic(articles, vecs, centroid, threshold)
        print(f"Topic filter: kept {len(articles)}/{before} (threshold={threshold})")
        if not articles:
            print("  ! Nothing passed the filter — try lowering threshold.")
            return 0
        for i, a in enumerate(articles):
            a["id"] = i

    upsert_articles(articles, vecs)
    print(f"Ingested {len(articles)} articles from {len(feeds)} feeds.")
    return len(articles)
