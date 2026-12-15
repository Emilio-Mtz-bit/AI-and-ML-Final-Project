"""Fetch ticker-tagged news from Massive (formerly Polygon.io), cached on disk.

Unlike Tavily, Massive tags every article with tickers, so one query per company
covers the whole window (up to 1,000 articles per page, paged with `next_url`).

Docs: https://massive.com/docs/rest/stocks/news  (GET /v2/reference/news)
"""
from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta

import requests

from fetch_news import CACHE as _TAVILY_CACHE
from fetch_news import parse_date

BASE = "https://api.massive.com/v2/reference/news"
CACHE = _TAVILY_CACHE.parent / "news_massive"
LIMIT = 1000          # maximum per page


def _get(url: str, params: dict | None, key: str) -> dict:
    for attempt in range(6):
        r = requests.get(url, params={**(params or {}), "apiKey": key}, timeout=60)
        if r.status_code == 429:                 # free plans are rate limited per minute
            wait = 15 * (attempt + 1)
            print(f"    Massive rate limit; waiting {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 401:
            raise SystemExit("Massive rejected the key: check MASSIVE_API_KEY in .env")
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Massive request kept hitting the rate limit: {url}")


def fetch_company(ticker: str, name: str, months: int = 6, refresh: bool = False) -> tuple[list[dict], int]:
    """Return (articles, requests_made) in the same shape as fetch_news.fetch_company."""
    key = os.getenv("MASSIVE_API_KEY")
    if not key:
        raise SystemExit("MASSIVE_API_KEY is missing from .env")
    end = date.today()
    start = end - timedelta(days=round(months * 30.4))
    path = CACHE / ticker / f"{start}_{end}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    requests_made = 0
    if path.exists() and not refresh:
        results = json.loads(path.read_text())
    else:
        results, url = [], BASE
        params = {"ticker": ticker, "published_utc.gte": start.isoformat(),
                  "published_utc.lte": f"{end.isoformat()}T23:59:59Z",
                  "order": "desc", "sort": "published_utc", "limit": LIMIT}
        while url:
            page = _get(url, params, key)
            requests_made += 1
            results += page.get("results", [])
            url, params = page.get("next_url"), None   # next_url already carries the query
        path.write_text(json.dumps(results, indent=1))

    articles = []
    for r in results:
        own = next((i for i in r.get("insights") or [] if i.get("ticker") == ticker), {})
        articles.append({
            "ticker": ticker,
            "title": (r.get("title") or "").strip(),
            "url": r.get("article_url", ""),
            "published": parse_date(r.get("published_utc")),
            "content": r.get("description") or "",
            "raw_content": "",                       # Massive has no article body
            "publisher": (r.get("publisher") or {}).get("name", ""),
            "n_tickers": len(r.get("tickers") or []),
            "massive_sentiment": own.get("sentiment"),
        })
    return articles, requests_made
