"""Fetch dated company news from Tavily, one call per weekly slice, cached on disk.

Why weekly slices: Tavily's `max_results` is capped at 20 per call, so one call over
6 months would return only 20 articles. One call per week gives up to 20 per week.

Docs: https://docs.tavily.com/documentation/api-reference/endpoint/search
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402  (loads .env)

from tavily import TavilyClient  # noqa: E402

CACHE = config.CACHE / "news"
MAX_RESULTS = 20          # Tavily maximum per call
SEARCH_DEPTH = "basic"    # 1 credit per call ("advanced" = 2)


def weekly_windows(months: int, today: date | None = None) -> list[tuple[date, date]]:
    """Non-overlapping 7-day windows going back `months` (30.4 days each) from today."""
    today = today or date.today()
    n_weeks = round(months * 30.4 / 7)
    out = []
    for i in range(n_weeks):
        end = today - timedelta(days=7 * i)
        start = end - timedelta(days=7)
        out.append((start, end))
    return out


def parse_date(s: str | None) -> datetime | None:
    """Tavily news dates look like 'Tue, 11 Mar 2025 17:00:00 GMT'; fall back to ISO."""
    if not s:
        return None
    try:
        d = parsedate_to_datetime(s)
    except (TypeError, ValueError):
        try:
            d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _search(client: TavilyClient, query: str, start: date, end: date) -> dict:
    for attempt in range(4):
        try:
            return client.search(
                query,
                topic="news",                     # turns on published_date
                search_depth=SEARCH_DEPTH,
                max_results=MAX_RESULTS,
                start_date=start.isoformat(),
                end_date=end.isoformat(),
                include_raw_content="text",       # full article text, no extra credits
                filter_by_published_date=True,    # drop undated / out-of-window results
                include_usage=True,
            )
        except Exception as e:  # rate limits (429) and transient errors: back off
            wait = 5 * (attempt + 1)
            print(f"    Tavily error ({type(e).__name__}: {e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Tavily search failed 4 times for {query} {start}..{end}")


def fetch_company(ticker: str, name: str, months: int = 6, refresh: bool = False,
                  windows: list[tuple[date, date]] | None = None) -> tuple[list[dict], int]:
    """Return (articles, credits_spent). Each article has ticker, window, title, url, ...

    `windows` limits the calls to some weekly windows (default: all of them).
    """
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise SystemExit("TAVILY_API_KEY is missing from .env")
    client = TavilyClient(api_key=key)
    folder = CACHE / ticker
    folder.mkdir(parents=True, exist_ok=True)
    query = f'"{name}" {ticker} stock news'

    articles, credits = [], 0
    for start, end in (weekly_windows(months) if windows is None else windows):
        path = folder / f"{start}_{end}.json"
        if path.exists() and not refresh:
            resp = json.loads(path.read_text())
        else:
            resp = _search(client, query, start, end)
            resp["_query"] = query
            path.write_text(json.dumps(resp, indent=1))
            credits += (resp.get("usage") or {}).get("credits", 1)
        for r in resp.get("results", []):
            articles.append({
                "ticker": ticker,
                "window_start": start.isoformat(),
                "title": (r.get("title") or "").strip(),
                "url": r.get("url", ""),
                "published": parse_date(r.get("published_date")),
                "content": r.get("content") or "",
                "raw_content": r.get("raw_content") or "",
                "tavily_score": r.get("score"),
            })
    return articles, credits


QUOTE_PAGE = re.compile(r"stock price|quote & history|price, news|stock quote", re.I)


def _norm_url(u: str) -> str:
    return re.sub(r"[?#].*$", "", u).rstrip("/").lower()


def _norm_title(t: str) -> str:
    t = re.sub(r"\s[-|–]\s[^-|–]{2,40}$", "", t)   # drop " - Reuters" style source suffix
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def clean(articles: list[dict], ticker: str, name: str) -> tuple[list[dict], dict]:
    """Dedupe (URL, then near-identical title) and keep only articles naming the company."""
    short = re.sub(r"\s+(technologies|technology|holdings|group|corporation|corp|inc)\.?$", "", name, flags=re.I)
    pat = re.compile(rf"\b({re.escape(short)}|{re.escape(ticker)})\b", re.I)
    seen_url, seen_title, kept = set(), set(), []
    stats = {"raw": len(articles), "no_date": 0, "dup": 0, "off_topic": 0}
    for a in sorted(articles, key=lambda a: a["published"] or datetime.min.replace(tzinfo=timezone.utc)):
        if a["published"] is None:
            stats["no_date"] += 1
            continue
        u, t = _norm_url(a["url"]), _norm_title(a["title"])
        if u in seen_url or (t and t in seen_title):
            stats["dup"] += 1
            continue
        seen_url.add(u)
        seen_title.add(t)
        # about the company: named in the headline, or at least twice in the snippets
        # (one passing mention, e.g. "Buffett's best investments ... Apple", is not enough)
        about = pat.search(a["title"]) or len(pat.findall(a["content"])) >= 2
        if not about or QUOTE_PAGE.search(a["title"]):
            stats["off_topic"] += 1
            continue
        kept.append(a)
    stats["kept"] = len(kept)
    return kept, stats
