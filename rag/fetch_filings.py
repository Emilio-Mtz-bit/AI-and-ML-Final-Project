"""Phase 1: download the 10-K / 10-Q text the RAG layer indexes.

For every company in the universe:
  * latest original 10-K (no 10-K/A)               -> Item 1A (Risk Factors), Item 7 (MD&A)
  * latest original 10-Q filed after that 10-K     -> Part I Item 2 (MD&A), Part II Item 1A
    (only the risk-factor paragraphs that are NOT already in the 10-K are kept)
  * bankruptcy test cases: only filings filed before the Chapter 11 date (config.TEST_CASES)
  * the full filing text is saved too, for the going-concern phrase scan in Phase 2

Outputs (contracts.SECTION_JSON_KEYS):
  data/filings/sections/{TICKER}_{10K|10Q}_{FY2026|FY2027Q1}.json
  data/filings/raw/{same name}.txt                 full text
  data/filings/fetch_report.csv                    one row per filing: sizes, flags, errors

Usage (from the project folder):
  .venv-rag/bin/python -m rag.fetch_filings                 # whole universe, skips files already saved
  .venv-rag/bin/python -m rag.fetch_filings MSFT WOLF       # only these tickers
  .venv-rag/bin/python -m rag.fetch_filings --force         # download again
"""
from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from datetime import date

import pandas as pd
from edgar import Company, set_identity

import config
from contracts import SECTION_JSON_KEYS, filing_stem
from rag.universe import load_universe

REPORT_CSV = config.DATA / "filings" / "fetch_report.csv"

# Below these word counts a section is flagged for a manual look (not dropped).
MIN_WORDS = {"item_1a": 1500, "item_7": 1500, "mdna": 800}
MIN_NEW_RF_WORDS = 80   # fewer new 10-Q risk-factor words than this -> treated as "no material changes"


# ---------------------------------------------------------------- text helpers
_PAGE_JUNK = re.compile(r"^\s*(table of contents|\d{1,3}|page \d{1,3}|-\s*\d{1,3}\s*-)\s*$", re.I)


def clean(text: str | None) -> str:
    """Light cleaning only: drop page numbers / 'Table of Contents' lines, normalise whitespace.
    Heavier cleaning (signature blocks, tables) happens in chunking."""
    if not text:
        return ""
    lines = [ln.rstrip() for ln in text.replace("\xa0", " ").splitlines()]
    lines = [ln for ln in lines if not _PAGE_JUNK.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def words(text: str) -> int:
    return len(text.split()) if text else 0


def _norm_para(p: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", p.lower())).strip()


REPEAT_CONTAINMENT = 0.8   # a 10-Q paragraph with >= 80% of its words in one 10-K paragraph is a repeat
MIN_PARA_WORDS = 8         # shorter lines (headings, fragments) are not judged on their own


def new_paragraphs(tenq_rf: str, tenk_rf: str) -> tuple[str, int, int]:
    """Paragraphs of the 10-Q risk factors that are not (near-)repeats of a 10-K risk-factor paragraph.

    Many companies copy the whole 10-K risk-factor section into every 10-Q with small edits, so an
    exact match keeps too much. Containment = share of the 10-Q paragraph's distinct words found in its
    closest 10-K paragraph; it also catches paragraphs that were split differently."""
    k_sets = [set(_norm_para(p).split()) for p in tenk_rf.split("\n") if p.strip()]
    paras = [p for p in tenq_rf.split("\n") if len(_norm_para(p).split()) >= MIN_PARA_WORDS]
    keep = []
    for p in paras:
        s = set(_norm_para(p).split())
        containment = max((len(s & k) / len(s) for k in k_sets), default=0.0)
        if containment < REPEAT_CONTAINMENT:
            keep.append(p)
    return "\n".join(keep), len(keep), len(paras)


# ---------------------------------------------------------------- fallback section finder
# Some filers (e.g. Intel) use their own layout: MD&A is a named chapter and the item numbers only
# appear in a cross-reference index at the end, so edgartools finds no "Item 7". The fallback looks
# for a heading LINE that starts with the section name, skips table-of-contents lines (they end in a
# page number), and keeps the candidate followed by the longest text before the next major heading.
_ITEM_PREFIX = r"^\s*(?:part\s+i{1,2}\s*[,.\-–]?\s*)?(?:item\s*\d+[a-z]?\s*[.:\-–]?\s*)?"
FALLBACK = {
    "mdna": {
        "start": _ITEM_PREFIX + r"management[’'`s]* discussion and analysis",
        "end": [r"quantitative and qualitative disclosures? about market risk", r"controls and procedures",
                r"financial statements and supplementary (?:data|details)", r"consolidated financial statements",
                r"report of independent registered public accounting firm", r"other key information",
                r"legal proceedings", r"risk factors"],
    },
    "risk_factors": {
        "start": _ITEM_PREFIX + r"risk factors\s*$",
        "end": [r"unresolved staff comments", r"cybersecurity", r"properties", r"legal proceedings",
                r"management[’'`s]* discussion and analysis", r"unregistered sales of equity securities"],
    },
}
MAX_FALLBACK_WORDS = 40000


def _is_heading(line: str) -> bool:
    return 0 < len(line.strip()) <= 160 and not re.search(r"\.{3,}|\s\d{1,3}\s*$", line)


def find_section(full_text: str, kind: str) -> str:
    spec = FALLBACK[kind]
    lines = full_text.splitlines()
    start_re = re.compile(spec["start"], re.I)
    end_re = re.compile(_ITEM_PREFIX + "(?:" + "|".join(spec["end"]) + ")", re.I)
    best = ""
    for i, ln in enumerate(lines):
        if not (_is_heading(ln) and start_re.match(ln)):
            continue
        j = i + 1
        while j < len(lines) and not (_is_heading(lines[j]) and end_re.match(lines[j])):
            j += 1
        seg = "\n".join(lines[i:j])
        if words(seg) > words(best) and words(seg) <= MAX_FALLBACK_WORDS:
            best = seg
    return best


_BY_REFERENCE = re.compile(r"incorporated (?:herein )?by reference|annual report to (?:stock|share)holders", re.I)


def exhibit13_mdna(filing) -> str:
    """MD&A from Exhibit 13 (Annual Report to Stockholders), for filers like IBM whose 10-K Item 7 only
    says 'incorporated herein by reference'. MD&A runs from the 'Management('s) Discussion' heading
    (or the start of the exhibit) to the auditor's report that opens the financial statements."""
    ex13 = [a for a in filing.attachments if str(a.document_type).upper().startswith("EX-13")]
    if not ex13:
        return ""
    t = clean(ex13[0].text())
    toc_end = len(" ".join(t.split()[:400]))            # skip the exhibit's table of contents
    start = re.compile(r"(?im)^\s*management[’'`s]*\s+discussion\b.*$").search(t, toc_end)
    s = start.start() if start else 0
    end = re.compile(r"(?i)report of independent registered public accounting firm").search(
        t, s + len(" ".join(t[s:].split()[:1000])))
    seg = t[s:end.start()] if end else ""
    return seg if 0 < words(seg) <= MAX_FALLBACK_WORDS else ""


def section_or_fallback(text: str | None, full_text: str, kind: str, min_words: int,
                        name: str, notes: list[str]) -> str:
    text = clean(text)
    if words(text) >= min_words:
        return text
    alt = clean(find_section(full_text, kind))
    if words(alt) > words(text):
        notes.append(f"{name} from fallback parser ({words(alt)} words; edgartools gave {words(text)})")
        return alt
    return text


# ---------------------------------------------------------------- filing helpers
def pick(company: Company, form: str, filed_before: str | None, filed_after: date | None = None):
    """Most recent original filing of `form` within the date window, or None."""
    filings = company.get_filings(form=form, amendments=False)
    best = None
    for f in filings:
        fd = f.filing_date
        if f.form != form:
            continue
        if filed_before and str(fd) >= filed_before:
            continue
        if filed_after and fd <= filed_after:
            continue
        if best is None or fd > best.filing_date:
            best = f
    return best


def fiscal_info(filing, form: str, company: Company) -> tuple[int, str]:
    """(fiscal_year, fiscal_period) from the filing's XBRL cover page; date-based fallback."""
    try:
        ei = filing.xbrl().entity_info
        fy, fp = int(ei["fiscal_year"]), str(ei["fiscal_period"]).upper()
        if (form == "10-K" and fp == "FY") or (form == "10-Q" and fp in {"Q1", "Q2", "Q3"}):
            return fy, fp
    except Exception:
        pass
    # fallback: fiscal year = year in which the fiscal year containing the period ends
    period = pd.Timestamp(filing.period_of_report)
    fye = str(company.fiscal_year_end or "1231")
    fye_month = int(fye[:2])
    fy = period.year if period.month <= fye_month else period.year + 1
    if form == "10-K":
        return fy, "FY"
    months_into_year = (period.month - fye_month) % 12
    return fy, f"Q{min(max(round(months_into_year / 3), 1), 3)}"


def save(ticker: str, cik: int, form: str, filing, company: Company, sections: dict, full_text: str,
         notes: list[str]) -> dict:
    fy, fp = fiscal_info(filing, form, company)
    stem = filing_stem(ticker, form, fy, fp)
    raw_path = config.FILINGS_RAW / f"{stem}.txt"
    raw_path.write_text(full_text)
    record = {
        "ticker": ticker, "cik": int(cik), "form_type": form,
        "fiscal_year": fy, "fiscal_period": fp,
        "period_end": str(filing.period_of_report), "filed_date": str(filing.filing_date),
        "accession_no": filing.accession_no, "url": filing.filing_url,
        "sections": sections,
        "full_text_path": str(raw_path.relative_to(config.ROOT)),
        # extras (not in the contract, useful for the UI and debugging)
        "company_name": company.name, "index_url": filing.homepage_url,
        "section_words": {k: words(v) for k, v in sections.items()},
        "notes": notes,
    }
    assert all(k in record for k in SECTION_JSON_KEYS)
    (config.SECTIONS / f"{stem}.json").write_text(json.dumps(record, indent=1))
    return record


def report_row(ticker: str, form: str, rec: dict | None, status: str, error: str = "") -> dict:
    row = {"ticker": ticker, "form_type": form, "status": status, "error": error}
    if rec:
        row.update({k: rec[k] for k in ("fiscal_year", "fiscal_period", "period_end", "filed_date", "accession_no")})
        row.update({f"words_{k}": v for k, v in rec["section_words"].items()})
        row["notes"] = "; ".join(rec["notes"])
    return row


# ---------------------------------------------------------------- per company
def fetch_company(ticker: str, cik, force: bool) -> list[dict]:
    rows = []
    existing = sorted(config.SECTIONS.glob(f"{ticker}_10*.json"))
    if existing and not force:
        for p in existing:
            rec = json.loads(p.read_text())
            rows.append(report_row(ticker, rec["form_type"], rec, "SKIPPED_EXISTS"))
        return rows

    company = Company(int(cik)) if pd.notna(cik) else Company(ticker)
    filed_before = (config.TEST_CASES.get(ticker) or {}).get("filed_before")

    # ---- 10-K
    tenk = pick(company, "10-K", filed_before)
    if tenk is None:
        return [report_row(ticker, "10-K", None, "NO_10K")]
    k_obj = tenk.obj()
    k_full = clean(k_obj.document.text())
    k_notes: list[str] = []
    k_sections = {
        "item_1a": section_or_fallback(k_obj.risk_factors, k_full, "risk_factors", MIN_WORDS["item_1a"],
                                       "item_1a", k_notes),
        "item_7": section_or_fallback(k_obj.management_discussion, k_full, "mdna", MIN_WORDS["item_7"],
                                      "item_7", k_notes),
    }
    if words(k_sections["item_7"]) < MIN_WORDS["item_7"] and _BY_REFERENCE.search(k_sections["item_7"]):
        ex = clean(exhibit13_mdna(tenk))
        if words(ex) >= MIN_WORDS["item_7"]:
            k_notes.append(f"item_7 from Exhibit 13, incorporated by reference ({words(ex)} words)")
            k_sections["item_7"] = ex
    short = [f"{k} short ({words(v)} words)" for k, v in k_sections.items() if words(v) < MIN_WORDS[k]]
    k_rec = save(ticker, company.cik, "10-K", tenk, company, k_sections, k_full, k_notes + short)
    rows.append(report_row(ticker, "10-K", k_rec, "CHECK" if short else "OK"))

    # ---- 10-Q filed after that 10-K
    tenq = pick(company, "10-Q", filed_before, filed_after=tenk.filing_date)
    if tenq is None:
        rows.append(report_row(ticker, "10-Q", None, "NO_10Q_AFTER_10K"))
        return rows
    q_obj = tenq.obj()
    q_full = clean(q_obj.document.text())
    q_notes: list[str] = []
    mdna = section_or_fallback(q_obj.get_item_with_part("Part I", "Item 2"), q_full, "mdna", MIN_WORDS["mdna"],
                               "mdna", q_notes)
    rf_full = clean(q_obj.get_item_with_part("Part II", "Item 1A"))
    rf_new, n_new, n_all = new_paragraphs(rf_full, k_sections["item_1a"])
    q_notes.append(f"10-Q risk factors: {n_new} of {n_all} paragraphs not in the 10-K ({words(rf_new)} words)")
    if words(rf_new) < MIN_NEW_RF_WORDS:
        rf_new = ""
        q_notes.append("risk factor update dropped (no material change)")
    if words(mdna) < MIN_WORDS["mdna"]:
        q_notes.append(f"mdna short ({words(mdna)} words)")
    q_rec = save(ticker, company.cik, "10-Q", tenq, company, {"mdna": mdna, "risk_factors_update": rf_new},
                 q_full, q_notes)
    rows.append(report_row(ticker, "10-Q", q_rec, "CHECK" if words(mdna) < MIN_WORDS["mdna"] else "OK"))
    return rows


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="*", help="only these tickers (default: whole universe)")
    ap.add_argument("--force", action="store_true", help="download again even if files exist")
    args = ap.parse_args()

    set_identity(config.sec_identity())
    config.SECTIONS.mkdir(parents=True, exist_ok=True)
    config.FILINGS_RAW.mkdir(parents=True, exist_ok=True)

    universe = load_universe()
    print(f"Universe: {len(universe)} companies ({universe['source'].iloc[0]})")
    if args.tickers:
        wanted = [t.upper() for t in args.tickers]
        universe = universe[universe["ticker"].isin(wanted)]
        missing = set(wanted) - set(universe["ticker"])
        if missing:
            print("Not in the universe, ignored:", sorted(missing))

    rows, t0 = [], time.time()
    for i, (ticker, cik) in enumerate(zip(universe["ticker"], universe["cik"]), start=1):
        try:
            new = fetch_company(ticker, cik, args.force)
        except Exception as e:
            new = [report_row(ticker, "-", None, "ERROR", f"{type(e).__name__}: {e}")]
            traceback.print_exc(limit=1)
        rows.extend(new)
        print(f"[{i}/{len(universe)}] {ticker:6s} " + " | ".join(f"{r['form_type']} {r['status']}" for r in new))

    report = pd.DataFrame(rows)
    if REPORT_CSV.exists() and args.tickers:      # partial run: update those tickers only
        old = pd.read_csv(REPORT_CSV)
        report = pd.concat([old[~old["ticker"].isin(report["ticker"])], report], ignore_index=True)
    report.sort_values(["ticker", "form_type"]).to_csv(REPORT_CSV, index=False)

    print(f"\nDone in {time.time() - t0:.0f}s. Report: {REPORT_CSV.relative_to(config.ROOT)}")
    print(report["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
