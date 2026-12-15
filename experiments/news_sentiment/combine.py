"""Combined news source: Massive first, Tavily only for thin weeks, publisher cap.

Rules (one 6-month run, split into the same 26 weekly windows Tavily uses):
1. Massive for every week (one request per ticker, ticker-tagged, high volume).
2. A week gets a Tavily call (1 credit) when Massive has fewer than
   MIN_MASSIVE_PER_WEEK relevant articles OR fewer than MIN_PUBLISHERS_PER_WEEK
   different publishers. The second rule matters for big names: Massive's feed is
   mostly The Motley Fool and Zacks, so Tavily adds other outlets. Small or
   distressed companies (WOLF, LAZR) run mostly on Tavily because of the first rule.
3. Both lists are cleaned with the same relevance filter, then merged and deduped.
4. Publisher cap: at most MAX_PER_PUBLISHER_WEEK articles per publisher (web domain)
   per week, so one site (Massive's feed is ~77% The Motley Fool) cannot set the
   average. The articles kept are the most focused ones: company in the headline
   first, then fewest other tickers tagged, then newest.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date

import fetch_massive
import fetch_news
from fetch_news import clean, weekly_windows

MIN_MASSIVE_PER_WEEK = 3
MIN_PUBLISHERS_PER_WEEK = 3
MAX_PER_PUBLISHER_WEEK = 3


def domain(url: str) -> str:
    m = re.search(r"//(?:www\.)?([^/:]+)", url or "")
    return m.group(1).lower() if m else ""


def _window_of(d: date, windows: list[tuple[date, date]]) -> tuple[date, date] | None:
    for start, end in windows:
        if start <= d < end or (d == end == windows[0][1]):   # today belongs to the latest week
            return start, end
    return None


def fetch_company(ticker: str, name: str, months: int = 6, refresh: bool = False) -> tuple[list[dict], dict]:
    """Return (articles, report). Articles are already cleaned and capped."""
    windows = weekly_windows(months)
    title_pat = re.compile(rf"\b({re.escape(ticker)}|{re.escape(name.split()[0])})\b", re.I)

    # 1. Massive for the whole window
    m_raw, m_requests = fetch_massive.fetch_company(ticker, name, months, refresh)
    m_kept, _ = clean(m_raw, ticker, name)
    for a in m_kept:
        w = _window_of(a["published"].date(), windows)
        a["window_start"] = w[0].isoformat() if w else None
    m_kept = [a for a in m_kept if a["window_start"]]
    per_week = Counter(a["window_start"] for a in m_kept)
    pubs_week = {k: {domain(a["url"]) for a in m_kept if a["window_start"] == k} for k in per_week}

    # 2. Tavily only where Massive is thin (few articles or few publishers)
    thin = [w for w in windows
            if per_week[w[0].isoformat()] < MIN_MASSIVE_PER_WEEK
            or len(pubs_week.get(w[0].isoformat(), ())) < MIN_PUBLISHERS_PER_WEEK]
    t_raw, t_credits = (fetch_news.fetch_company(ticker, name, months, refresh, windows=thin)
                        if thin else ([], 0))

    # 3. Merge and clean together (dedupes across the two sources too)
    for a in m_raw:
        a["source"] = "massive"
    for a in t_raw:
        a["source"] = "tavily"
        a.setdefault("n_tickers", 1)
    thin_starts = {w[0].isoformat() for w in thin}
    merged, _ = clean(m_kept + t_raw, ticker, name)
    for a in merged:
        if a["source"] == "massive":
            continue
        w = _window_of(a["published"].date(), windows)
        a["window_start"] = w[0].isoformat() if w else a["window_start"]
    # a Tavily article only fills a thin week (Tavily dates can drift past its window)
    merged = [a for a in merged if a["source"] == "massive" or a["window_start"] in thin_starts]

    # 4. Publisher cap per week
    for a in merged:
        a["publisher_domain"] = domain(a["url"])
    def focus(a):
        return (0 if title_pat.search(a["title"]) else 1, a.get("n_tickers") or 1,
                -a["published"].timestamp())
    seen, capped = Counter(), []
    for a in sorted(merged, key=focus):
        k = (a["window_start"], a["publisher_domain"])
        if seen[k] < MAX_PER_PUBLISHER_WEEK:
            seen[k] += 1
            capped.append(a)
    capped.sort(key=lambda a: a["published"])

    src = Counter(a["source"] for a in capped)
    pubs = Counter(a["publisher_domain"] for a in capped)
    top, top_n = pubs.most_common(1)[0] if pubs else ("-", 0)
    report = {
        "massive_kept": len(m_kept), "tavily_weeks": len(thin), "tavily_credits": t_credits,
        "massive_requests": m_requests, "merged": len(merged), "after_cap": len(capped),
        "from_massive": src["massive"], "from_tavily": src["tavily"],
        "top_publisher": top, "top_share": top_n / len(capped) if capped else 0.0,
    }
    return capped, report
