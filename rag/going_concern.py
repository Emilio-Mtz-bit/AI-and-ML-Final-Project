"""Going-concern check: exact phrase scan over the FULL text of a company's 10-K and 10-Q.

Why not only semantic search: (1) top-k search always returns something, so "not found" would mean
nothing; (2) the language usually sits in the auditor's report and the notes (Item 8), which are not
indexed. Each match becomes a citable snippet with its own ID (e.g. WOLF_10Q_FY2025Q3_GC_001).

Two levels, because "ability to continue as a going concern" also appears in healthy companies' filings
about someone else (an investee, a partner) or as a hypothetical ("could adversely impact our ability
to continue as a going concern"):
  strong  the snippet contains BOTH "substantial doubt" and "going concern" -> sets found = True
  other   any other mention -> reported in other_mentions, does not set found
"""
from __future__ import annotations

import json
import re

import config
from contracts import filing_stem

PHRASE_RE = re.compile("|".join(re.escape(p) for p in sorted(config.GOING_CONCERN_PHRASES, key=len, reverse=True)),
                       re.I)
SNIPPET_CHARS = 350     # context on each side of a match, then trimmed to sentence boundaries


def _is_strong(snippet: str) -> bool:
    low = snippet.lower()
    return "substantial doubt" in low and "going concern" in low


def _snippet(text: str, start: int, end: int) -> tuple[int, int]:
    a, b = max(0, start - SNIPPET_CHARS), min(len(text), end + SNIPPET_CHARS)
    left = max(text.rfind(". ", a, start), text.rfind("\n", a, start))
    right_candidates = [i for i in (text.find(". ", end, b), text.find("\n", end, b)) if i != -1]
    return (left + 1 if left != -1 else a), (min(right_candidates) + 1 if right_candidates else b)


def going_concern_scan(ticker: str) -> dict:
    ticker = ticker.upper().strip()
    matches, others, scanned = [], [], []
    for path in sorted(config.SECTIONS.glob(f"{ticker}_10*.json")):
        rec = json.loads(path.read_text())
        text = (config.ROOT / rec["full_text_path"]).read_text()
        stem = filing_stem(ticker, rec["form_type"], rec["fiscal_year"], rec["fiscal_period"])
        scanned.append({"form_type": rec["form_type"], "fiscal_year": rec["fiscal_year"],
                        "fiscal_period": rec["fiscal_period"], "filed_date": rec["filed_date"]})
        spans = []
        for m in PHRASE_RE.finditer(text):           # merge matches whose snippets overlap
            s, e = _snippet(text, m.start(), m.end())
            if spans and s <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(e, spans[-1][1]), spans[-1][2] + [m.group(0).lower()])
            else:
                spans.append((s, e, [m.group(0).lower()]))
        for n, (s, e, phrases) in enumerate(spans, start=1):
            sid = f"{stem}_GC_{n:03d}"
            snippet = re.sub(r"\s+", " ", text[s:e]).strip()
            (matches if _is_strong(snippet) else others).append({
                "chunk_id": sid, "citation": f"[P:{sid}]", "ticker": ticker,
                "form_type": rec["form_type"], "fiscal_year": rec["fiscal_year"],
                "fiscal_period": rec["fiscal_period"], "period_end": rec.get("period_end", ""),
                "filed_date": rec["filed_date"], "url": rec["url"],
                "section_name": "Full filing text (going-concern scan)",
                "phrases": sorted(set(phrases)), "text": snippet,
            })
    return {"found": bool(matches), "n_matches": len(matches), "matches": matches,
            "other_mentions": others, "filings_scanned": scanned, "phrases": config.GOING_CONCERN_PHRASES,
            "rule": "found = a passage with both 'substantial doubt' and 'going concern'"}
