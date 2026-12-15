"""The fixed filing checklist run for every company (no LLM): 4 queries, same every time.

  main_risks      risk factors, newest first                  10-Q update top-1 + 10-K top-2 (10-K top-3 if none)
  liquidity_debt  MD&A, newest filing first                  10-Q top-2 + 10-K top-1 (10-K top-3 if no 10-Q)
  going_concern   full-text phrase scan (+ semantic check)    found / not found, with snippets
  outlook         MD&A, newest filing first                  10-Q top-1 + 10-K top-1 (10-K top-2 if no 10-Q)

"Newest first" is done with a per-filing quota instead of a score bonus: simple to explain and test.
Each query searches 15 candidates, drops boilerplate (section intros, "general risks", forward-looking
disclaimers, accounting-policy sections) and keeps one passage per risk factor / sub-section.
"""
from __future__ import annotations

import re

import config
from rag.going_concern import going_concern_scan
from rag.retriever import get_retriever

QUERIES = {
    "main_risks": "most significant risks that could materially harm the business, financial condition "
                  "or results of operations",
    "liquidity_debt": "liquidity and capital resources: cash, debt, borrowings, credit facilities, covenants "
                      "and ability to fund operations and meet obligations",
    "going_concern": "substantial doubt about the company's ability to continue as a going concern",
    "outlook": "overview of recent business developments, key trends and how management expects demand, "
               "revenue, margins and investment to evolve",
}

# Boilerplate that matches generic queries but says nothing company-specific
BOILERPLATE_SUB = re.compile(r"forward[- ]looking|critical accounting|accounting pronouncements|statement of management|"
                             r"responsibility for financial|general risk|non-gaap|use of estimates|"
                             r"(?:^|> )(?:any of )?the foregoing", re.I)
BOILERPLATE_TEXT = re.compile(r"^(?:any of the foregoing|the foregoing|this (?:report|quarterly report) "
                              r"(?:includes|contains) (?:estimates|forward-looking))|safe harbor", re.I)
CANDIDATES = 15


def _is_boilerplate(p: dict) -> bool:
    intro = p["chunk_id"].endswith("_001") and not p["subheading"]      # section intro paragraph
    return intro or bool(BOILERPLATE_SUB.search(p["subheading"])) or bool(BOILERPLATE_TEXT.search(p["text"][:300]))


def _pick(r, query: str, ticker: str, section: str, form_type: str | None, k: int) -> dict:
    """Search wider, drop boilerplate, keep one passage per risk factor / sub-section (diversity)."""
    res = r.search(query, ticker, section=section, form_type=form_type, k=CANDIDATES, min_10q=0)  # own quota below
    picked, seen = [], set()
    for p in res["passages"]:
        key = p["subheading"] or p["chunk_id"]
        if _is_boilerplate(p) or key in seen:
            continue
        picked.append(p)
        seen.add(key)
        if len(picked) == k:
            break
    top = max((p["score"] for p in picked), default=0.0)
    low = not picked or (config.LOW_CONFIDENCE_SCORE is not None and top < config.LOW_CONFIDENCE_SCORE)
    return {"passages": picked, "top_score": top, "low_confidence": low}


def _quota(r, query: str, ticker: str, section: str, q_k: int, k_only: int) -> dict:
    """Newest filing first: q_k passages from the 10-Q (if any), the rest from the 10-K."""
    has_10q = not r._subset(ticker, section, "10-Q").empty
    parts = []
    if has_10q:
        parts.append(_pick(r, query, ticker, section, "10-Q", q_k))
        parts.append(_pick(r, query, ticker, section, "10-K", k_only - q_k))
    else:
        parts.append(_pick(r, query, ticker, section, "10-K", k_only))
    passages = [p for part in parts for p in part["passages"]]
    top = max((p["score"] for p in passages), default=0.0)
    return {"query": query, "passages": passages, "top_score": top,
            "low_confidence": any(part["low_confidence"] for part in parts) or not passages,
            "sources": "10-Q + 10-K" if has_10q else "10-K only (no 10-Q filed after the 10-K)"}


def run_checklist(ticker: str) -> dict:
    r = get_retriever()
    ticker = ticker.upper().strip()

    main = {"query": QUERIES["main_risks"], **_quota(r, QUERIES["main_risks"], ticker, "1A", q_k=1, k_only=3)}
    liquidity = _quota(r, QUERIES["liquidity_debt"], ticker, "MDA", q_k=2, k_only=3)
    outlook = _quota(r, QUERIES["outlook"], ticker, "MDA", q_k=1, k_only=2)

    scan = going_concern_scan(ticker)
    semantic = r.search(QUERIES["going_concern"], ticker, k=2, min_10q=0)
    gc_min = config.GOING_CONCERN_MIN_SCORE
    supporting = [p for p in semantic["passages"] if gc_min is not None and p["score"] >= gc_min]
    going = {
        "query": QUERIES["going_concern"],
        "found": scan["found"],
        "status": "going-concern language found" if scan["found"] else "no going-concern language found",
        "passages": scan["matches"] + supporting,
        "other_mentions": scan["other_mentions"],      # e.g. about an investee or a hypothetical; not flagged
        "filings_scanned": scan["filings_scanned"],
        "semantic_top_score": semantic["top_score"],
        "low_confidence": False,          # the phrase scan is exact: found / not found is reliable
    }
    return {"ticker": ticker, "main_risks": main, "liquidity_debt": liquidity,
            "going_concern": going, "outlook": outlook}
