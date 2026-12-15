"""Data contracts between the team's components (rag_agent_plan.md, section 3).

Teammate files: column names and types taken from ML_FinalProject_Unsupervised_v2.ipynb
(universe.csv, ratios.parquet, clusters.parquet) and the agreed scores.parquet columns.
RAG outputs: the section JSON, chunk metadata, chunk IDs and citation format.

Run `python contracts.py` to check every file in data/shared/ against its contract.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# ====================================================================== teammate files
# column -> pandas dtype kind ("O" object/string, "i" int, "f" float, "b" bool, "M" datetime)
# None = any kind accepted (e.g. dates saved as strings or as date objects)

UNIVERSE_COLUMNS = {           # owner: unsupervised (Step 1)
    "ticker": "O", "name": "O", "gics_sub_industry": "O", "role": "O",  # role: fit | test_case
    "cik": None, "sec_name": "O", "sic": None, "sic_description": "O",
    "latest_10k_date": None, "status": "O",                          # status starts with "OK" if usable
}

RATIOS_COLUMNS = {             # owner: unsupervised (Step 3); one row per ticker per fiscal year
    "ticker": "O", "fiscal_year": "i", "fiscal_year_end": None,
    "gross_margin": "f", "op_margin": "f", "net_margin": "f", "roe": "f", "roa": "f",
    "rev_growth": "f", "rd_intensity": "f", "sbc_intensity": "f", "fcf_margin": "f",
    "debt_to_equity": "f", "debt_to_assets": "f", "current_ratio": "f",
    "interest_coverage": "f", "asset_turnover": "f", "log_revenue": "f",
    "is_test_case": "b", "notes": "O",
}

CLUSTERS_COLUMNS = {           # owner: unsupervised (Step 6.7); one row per ticker
    "ticker": "O", "cluster_id": "i", "cluster_label": "O", "pc1": "f", "pc2": "f",
    "dbscan_outlier": None,          # nullable boolean (NA for test cases)
    "nearest_peers": "O",            # JSON string: list of 5 tickers
    "cluster_stability": "f", "fitted": "b", "low_reliability": "b", "data_as_of": "O",
}

TEAMMATE_FILES = {
    "universe.csv": UNIVERSE_COLUMNS,
    "ratios.parquet": RATIOS_COLUMNS,
    "clusters.parquet": CLUSTERS_COLUMNS,
}

# ====================================================================== supervised model (swappable)
# The app does not assume what the supervised model predicts. config.SUPERVISED_TASK names one entry of
# TASKS below; that entry says which file holds the scores, how to read its columns, and every piece of
# wording the card, flags, memo and agent use. Swapping the model = a new score file + (if the question
# changes) a new TASKS entry + one line in config.py. No UI, agent or memo code changes.

SIGNAL_COLUMNS = {             # one row per ticker, after renaming with task["columns"]
    "ticker": "O",
    "prob": "f",                     # model probability, 0-1 (meaning given by task["prob_label"])
    "signal_class": "O",             # one of task["classes"]
    "top_drivers": "O",              # JSON string: [{"feature", "label", "value", "effect": "up"|"down"}], top 3
    "reliability": "O",              # "ok" | "low"
    "reliability_reason": "O",       # short text, "" when ok
    "model_version": "O",            # e.g. "outperform_gbm_v2"; "fake_v0" marks a placeholder file
    "data_as_of": "O",               # date of the data that was scored
}

TASKS = {
    # ---- the current team choice: stock vs. S&P 500 after a filing (Supervised Model/..._v2.ipynb)
    "outperform_spy": {
        "file": "scores_outperform.parquet",
        "columns": {},                       # the file already uses SIGNAL_COLUMNS names
        "card_title": "MARKET SIGNAL (supervised)",
        "name": "Market signal",             # short name in tables, flags and the memo section title
        "question": "Will the stock beat the S&P 500 (SPY) over the 63 trading days after its latest 10-K or 10-Q?",
        "prob_label": "model probability of beating SPY over the next 63 trading days",
        "classes": {"Likely to outperform": "good", "Neutral": "neutral", "Likely to underperform": "bad"},
        "driver_up": "raises the chance of beating SPY",
        "driver_down": "lowers the chance of beating SPY",
        "flag_classes": {"Likely to underperform": ("info", "Market signal: the model ranks this filing in the "
                                                             "bottom 10% for beating SPY next quarter (weak model).")},
        # wording for the LLM (memo section + agent); numbers come from the score file's metadata
        "llm_rule": ("The market signal is a statistical model's ranking of how likely the stock is to beat the "
                     "S&P 500 over the 63 trading days after its latest filing. It is weak evidence (see "
                     "model_evidence): report its class, probability and top drivers as a model output, always "
                     "with its weak track record, never as a forecast, price view or recommendation."),
    },
    # ---- the original idea (credit / distress risk); data/shared/scores.parquet holds placeholder scores
    "distress": {
        "file": "scores.parquet",
        "columns": {"distress_prob": "prob", "distress_class": "signal_class", "reliability_flag": "reliability"},
        "card_title": "RISK SCORE (supervised)",
        "name": "Risk score",
        "question": "How likely is the company to fall into financial distress?",
        "prob_label": "probability of financial distress",
        "classes": {"Low": "good", "Elevated": "neutral", "High": "bad"},
        "driver_up": "raises risk",
        "driver_down": "lowers risk",
        "flag_classes": {"High": ("red_flag", "High risk score.")},
        "llm_rule": "The risk score is the model's probability of financial distress, with its class and drivers.",
    },
}


def task(name: str | None = None) -> dict:
    """The task description (with its key) for config.SUPERVISED_TASK or the given name."""
    if name is None:
        import config
        name = config.SUPERVISED_TASK
    return {"key": name, **TASKS[name]}


def read_signal_frame(df: pd.DataFrame, t: dict) -> pd.DataFrame:
    """A task's score file with its columns renamed to SIGNAL_COLUMNS."""
    return df.rename(columns=t["columns"])

# ====================================================================== RAG outputs
FORM_TYPES = ("10-K", "10-Q")

# section keys inside a section JSON, and the short code used in chunk IDs
SECTION_CODES = {
    "10-K": {"item_1a": "1A", "item_7": "MDA"},
    "10-Q": {"mdna": "MDA", "risk_factors_update": "1A"},
}

SECTION_JSON_KEYS = (          # data/filings/sections/{ticker}_{form}_{period}.json
    "ticker", "cik", "form_type", "fiscal_year", "fiscal_period",   # fiscal_period: FY | Q1 | Q2 | Q3
    "period_end", "filed_date", "accession_no", "url",
    "sections",                # dict: section key -> text
    "full_text_path",          # path to the full filing text (going-concern scan)
)

CHUNK_METADATA_KEYS = (
    "chunk_id", "ticker", "form_type", "fiscal_year", "fiscal_period", "period_end",
    "filed_date", "section", "subheading", "url", "n_tokens",
)

CHECKLIST_QUERIES = ("main_risks", "liquidity_debt", "going_concern", "outlook")

# ---------------------------------------------------------------------- chunk IDs
# MSFT_10K_FY2025_1A_014   MSFT_10Q_FY2026Q1_MDA_003
# GC = going-concern snippet from the full-text scan (not an indexed chunk): WOLF_10Q_FY2025Q3_GC_001
CHUNK_ID_RE = re.compile(
    r"^(?P<ticker>[A-Z.]+)_(?P<form>10K|10Q)_FY(?P<fy>\d{4})(?P<q>Q[1-3])?_(?P<sec>1A|MDA|GC)_(?P<n>\d{3})$"
)


def filing_stem(ticker: str, form_type: str, fiscal_year: int, fiscal_period: str) -> str:
    """MSFT_10K_FY2026, MSFT_10Q_FY2027Q1: file name of a filing and prefix of its chunk IDs."""
    period = f"FY{fiscal_year}" + ("" if fiscal_period == "FY" else fiscal_period)
    return f"{ticker.upper()}_{form_type.replace('-', '')}_{period}"


def make_chunk_id(ticker: str, form_type: str, fiscal_year: int, fiscal_period: str,
                  section_code: str, n: int) -> str:
    return f"{filing_stem(ticker, form_type, fiscal_year, fiscal_period)}_{section_code}_{n:03d}"


def parse_chunk_id(chunk_id: str) -> dict | None:
    m = CHUNK_ID_RE.match(chunk_id)
    return m.groupdict() if m else None

# ---------------------------------------------------------------------- citations
# Passage: [P:MSFT_10K_FY2025_1A_014]   Tool result: [T:ratios]
CITATION_RE = re.compile(r"\[(?P<kind>P|T):(?P<ref>[A-Za-z0-9_.]+)\]")
TOOL_CITATION_NAMES = ("ratios", "peers", "signal", "compare_companies", "checklist", "filings", "events")


def citations_in(text: str) -> list[tuple[str, str]]:
    return [(m["kind"], m["ref"]) for m in CITATION_RE.finditer(text)]

# ====================================================================== validation
_KIND_CHECKS = {
    "O": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s),
    "i": pd.api.types.is_integer_dtype,
    "f": lambda s: pd.api.types.is_float_dtype(s) or pd.api.types.is_integer_dtype(s),
    "b": pd.api.types.is_bool_dtype,
}


def validate_frame(df: pd.DataFrame, columns: dict[str, str | None], name: str) -> list[str]:
    """Return a list of problems (empty = the file meets its contract). Extra columns are fine."""
    problems = []
    for col, kind in columns.items():
        if col not in df.columns:
            problems.append(f"{name}: missing column '{col}'")
        elif kind and not _KIND_CHECKS[kind](df[col]):
            problems.append(f"{name}: column '{col}' has dtype {df[col].dtype}, expected kind '{kind}'")
    if "ticker" in df.columns and name != "ratios.parquet" and df["ticker"].duplicated().any():
        problems.append(f"{name}: duplicate tickers {df.loc[df['ticker'].duplicated(), 'ticker'].tolist()[:5]}")
    return problems


def validate_scores(df: pd.DataFrame, task_name: str | None = None) -> list[str]:
    """Check a task's score file (default: config.SUPERVISED_TASK) against SIGNAL_COLUMNS and the task's classes."""
    t = task(task_name)
    df = read_signal_frame(df, t)
    name = t["file"]
    problems = validate_frame(df, SIGNAL_COLUMNS, name)
    if not problems:
        ok = df[df["prob"].notna()]          # a company the model could not score has prob = NaN
        if not ok["prob"].between(0, 1).all():
            problems.append(f"{name}: prob outside 0-1")
        if not ok["signal_class"].isin(list(t["classes"])).all():
            problems.append(f"{name}: signal_class not in {list(t['classes'])}")
        if not df["reliability"].isin(["ok", "low"]).all():
            problems.append(f"{name}: reliability must be 'ok' or 'low'")
    return problems


def check_shared(folder: Path) -> dict[str, list[str] | str]:
    report = {}
    for fname, columns in TEAMMATE_FILES.items():
        path = folder / fname
        if not path.exists():
            report[fname] = "MISSING"
            continue
        df = pd.read_csv(path) if fname.endswith(".csv") else pd.read_parquet(path)
        report[fname] = validate_frame(df, columns, fname)
    for key, t in TASKS.items():                 # every supervised task whose score file exists
        path = folder / t["file"]
        if path.exists():
            report[t["file"]] = validate_scores(pd.read_parquet(path), key)
    return report


if __name__ == "__main__":
    import config

    print(f"supervised task in use: {config.SUPERVISED_TASK} ({TASKS[config.SUPERVISED_TASK]['file']})")
    for fname, result in check_shared(config.SHARED).items():
        status = result if isinstance(result, str) else ("OK" if not result else "PROBLEMS")
        print(f"{fname:26s} {status}")
        if isinstance(result, list):
            for p in result:
                print("   -", p)
