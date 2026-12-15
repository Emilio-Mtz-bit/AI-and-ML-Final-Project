"""The agent's tools (plan §4.4): small, read-only functions over the teammates' files and the filing index.

Rules every tool follows
  * Read-only: they only read files in data/shared/ and the RAG index.
  * One universe: a ticker outside universe.csv raises ToolInputError with a clear message
    (call_tool() turns that into {"error": ...} for the LLM instead of crashing).
  * Numbers come from here, never from the LLM (context engineering). Each result carries
    "citation": "[T:<name>]" so the memo can cite it, and "data_as_of" so stale data is visible.
  * JSON-serialisable output (plain floats/str/lists, NaN -> None).

Tools: get_ratios, get_peer_group, compare_companies, get_model_signal, search_filings.
TOOL_SCHEMAS describes them for the LLM's tool use (Phase 5).
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from contracts import read_signal_frame, task  # noqa: E402
from rag import retriever  # noqa: E402

# ---------------------------------------------------------------- ratio metadata
# Ratios shown to the analyst (log_revenue is a model input only). direction: +1 higher is better,
# -1 lower is better, 0 neither (a choice, e.g. R&D spending).
RATIOS = {
    "gross_margin":      ("Gross margin", "pct", +1),
    "op_margin":         ("Operating margin", "pct", +1),
    "net_margin":        ("Net margin", "pct", +1),
    "fcf_margin":        ("Free-cash-flow margin", "pct", +1),
    "roe":               ("Return on equity", "pct", +1),
    "roa":               ("Return on assets", "pct", +1),
    "rev_growth":        ("Revenue growth (YoY)", "pct", +1),
    "rd_intensity":      ("R&D / revenue", "pct", 0),
    "sbc_intensity":     ("Stock comp / revenue", "pct", 0),
    "debt_to_equity":    ("Debt / equity", "x", -1),
    "debt_to_assets":    ("Debt / assets", "pct", -1),
    "current_ratio":     ("Current ratio", "x", +1),
    "interest_coverage": ("Interest coverage", "x", +1),
    "asset_turnover":    ("Asset turnover", "x", +1),
}
# Data caveats the unsupervised notebook writes in ratios.notes, in analyst language
NOTE_TEXT = {
    "no_interest_cov_capped": "interest coverage capped at 100x (little or no interest expense)",
    "no_debt_tag_set_0": "no debt reported in XBRL; debt set to 0",
    "negative_equity": "negative shareholders' equity; debt/equity and ROE not meaningful",
    "rd_missing_set_0": "no R&D expense reported; set to 0",
    "op_income_from_pretax": "operating income estimated from pre-tax income",
    "op_income_from_total_costs": "operating income estimated from revenue minus total costs",
}
NOT_MEANINGFUL = {"negative_equity": ("debt_to_equity", "roe")}
BORDERLINE_STABILITY = 0.7      # the notebook's own cut-off for "borderline" cluster membership
MAX_COMPARE = 8                 # compare_companies: at most this many tickers


class ToolInputError(ValueError):
    """Bad input from the caller (unknown ticker, unknown metric...). Message is shown to the user/LLM."""


# ---------------------------------------------------------------- loading (cached, read-only)
def _clean(v):
    """numpy/pandas scalars -> plain Python; NaN/NA -> None."""
    if v is None or v is pd.NA:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else round(float(v), 4)
    if isinstance(v, pd.Timestamp):
        return v.date().isoformat()
    return v


@lru_cache(maxsize=1)
def universe() -> pd.DataFrame:
    return pd.read_csv(config.UNIVERSE_CSV, dtype={"cik": str}).set_index("ticker")


@lru_cache(maxsize=1)
def ratios() -> pd.DataFrame:
    df = pd.read_parquet(config.RATIOS_PARQUET)
    df["fiscal_year_end"] = pd.to_datetime(df["fiscal_year_end"]).dt.date.astype(str)
    return df.sort_values(["ticker", "fiscal_year_end"])


@lru_cache(maxsize=1)
def latest_ratios() -> pd.DataFrame:
    return ratios().groupby("ticker").tail(1).set_index("ticker")


@lru_cache(maxsize=1)
def clusters() -> pd.DataFrame:
    return pd.read_parquet(config.CLUSTERS_PARQUET).set_index("ticker")


@lru_cache(maxsize=1)
def scores() -> pd.DataFrame:
    """The current supervised task's score file, with neutral column names (contracts.SIGNAL_COLUMNS)."""
    return read_signal_frame(pd.read_parquet(config.scores_path()), task()).set_index("ticker")


@lru_cache(maxsize=1)
def scores_meta() -> dict:
    """The model's evidence written next to the score file (empty if the scoring script wrote none)."""
    p = config.scores_meta_path()
    return json.loads(p.read_text()) if p.exists() else {}


def model_evidence() -> str | None:
    """One plain sentence on how well the supervised model did when it was tested."""
    m = scores_meta()
    e = m.get("evidence") or {}
    if not e:
        return None
    return (f"Tested walk-forward over 8 years (mean AUC {e['cv_mean_auc']:.3f}) and on a 2023+ holdout "
            f"(AUC {e['holdout_auc']:.3f}, 95% interval {e['ci_low']:.3f}-{e['ci_high']:.3f}, "
            f"p-value {e['p_value']:.2f}); 0.5 is a coin flip, so this is a weak, not statistically "
            "significant signal.")


@lru_cache(maxsize=1)
def peer_model() -> dict:
    # joblib = pickle, which can run code when loaded: only load the team's own file (produced by the
    # unsupervised notebook, locally or by the teammate), never one downloaded from elsewhere.
    return joblib.load(config.PEER_MODEL)


@lru_cache(maxsize=1)
def cluster_profiles() -> dict[str, list[dict]]:
    """Most distinctive features per cluster, computed exactly as the unsupervised notebook does
    (average standardized value of the training companies; verified to match its printed output)."""
    m = peer_model()
    feats = m["features"]
    x = latest_ratios().loc[m["train_tickers"], feats].astype(float)
    x = x.fillna(pd.Series(m["fill_medians"])).clip(lower=pd.Series(m["winsor_lower"]),
                                                     upper=pd.Series(m["winsor_upper"]), axis=1)
    z = pd.DataFrame(m["scaler"].transform(x), index=x.index, columns=feats)
    labels = clusters().loc[z.index, "cluster_label"]
    out = {}
    for label, row in z.groupby(labels).mean().iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index)[:3]
        out[label] = [{"feature": f, "name": RATIOS.get(f, (f,))[0], "z": round(float(v), 2),
                       "direction": "high" if v > 0 else "low"} for f, v in top.items()]
    return out


def check_ticker(ticker: str) -> str:
    t = str(ticker or "").upper().strip()
    if t not in universe().index:
        raise ToolInputError(f"{t or '(empty)'} is not in the analysed universe of {len(universe())} "
                             "US-listed technology companies, so there is no data or filing index for it.")
    return t


def _notes(t: str) -> list[str]:
    raw = str(latest_ratios().at[t, "notes"] or "")
    return [n for n in raw.split(";") if n]


def _company(t: str) -> dict:
    u = universe().loc[t]
    return {"ticker": t, "name": u["name"], "sub_industry": u["gics_sub_industry"],
            "is_test_case": u["role"] == "test_case"}


# ---------------------------------------------------------------- tool 1: ratios vs. peers
def get_ratios(ticker: str) -> dict:
    """Latest-year ratios and 3-year history, each compared with the company's cluster peers."""
    t = check_ticker(ticker)
    hist = ratios()[ratios().ticker == t]
    latest = latest_ratios().loc[t]
    notes = _notes(t)
    nm = {r for n in notes for r in NOT_MEANINGFUL.get(n, ())}

    label = clusters().at[t, "cluster_label"]
    lr = latest_ratios()
    fitted_peers = [p for p, row in clusters().iterrows() if row["cluster_label"] == label and row["fitted"] and p != t]
    near = json.loads(clusters().at[t, "nearest_peers"])

    metrics = {}
    for key, (name, unit, direction) in RATIOS.items():
        value = latest[key]
        peer_vals = lr.loc[fitted_peers, key].dropna().astype(float)
        entry = {"name": name, "unit": unit, "value": _clean(value),
                 "history": {str(int(fy)): _clean(v) for fy, v in zip(hist.fiscal_year, hist[key])},
                 "cluster_median": _clean(peer_vals.median()) if len(peer_vals) else None,
                 "nearest_peers_median": _clean(lr.loc[near, key].dropna().astype(float).median()),
                 "cluster_percentile": None, "vs_peers": None, "assessment": None,
                 "not_meaningful": key in nm}
        if value is not None and not pd.isna(value) and len(peer_vals) and key not in nm:
            pct = float((peer_vals < value).mean() * 100 + (peer_vals == value).mean() * 50)
            entry["cluster_percentile"] = round(pct)
            entry["vs_peers"] = "high" if pct >= 75 else "low" if pct <= 25 else "typical"
            if direction and entry["vs_peers"] != "typical":
                good = (entry["vs_peers"] == "high") == (direction > 0)
                entry["assessment"] = "better than peers" if good else "worse than peers"
            else:
                entry["assessment"] = "in line with peers" if entry["vs_peers"] == "typical" else "neutral"
        metrics[key] = entry

    return {"citation": "[T:ratios]", **_company(t),
            "fiscal_year": int(latest["fiscal_year"]), "data_as_of": latest["fiscal_year_end"],
            "revenue_usd": _clean(latest["raw_revenue"]),
            "peer_group": {"cluster_label": label, "n_peers": len(fitted_peers), "nearest_peers": near},
            "metrics": metrics,
            "data_notes": [NOTE_TEXT.get(n, n) for n in notes],
            "method": "Percentile within the company's cluster (fitted companies only, latest fiscal year). "
                      "'high'/'low' = top/bottom quartile."}


# ---------------------------------------------------------------- tool 2: peer group
def get_peer_group(ticker: str) -> dict:
    """Which cluster the company is in, what the cluster means, and its nearest peers."""
    t = check_ticker(ticker)
    row = clusters().loc[t]
    label = row["cluster_label"]
    members = sorted(p for p, r in clusters().iterrows() if r["cluster_label"] == label and r["fitted"])
    near = json.loads(row["nearest_peers"])
    stability = _clean(row["cluster_stability"])
    m = peer_model()

    caveats = []
    if not row["fitted"]:
        caveats.append("Not used to fit the clusters (test case); assigned to the nearest cluster afterwards.")
    if row["low_reliability"]:
        caveats.append("Low reliability: the company is far from every cluster centre (distance above the "
                       "notebook's threshold), so the cluster name fits it poorly; rely on the nearest peers.")
    if stability is not None and stability < BORDERLINE_STABILITY:
        caveats.append(f"Borderline member (stability {stability:.3f}, below {BORDERLINE_STABILITY}): the nearest "
                       "peers are a better guide than the cluster name.")
    if _clean(row["dbscan_outlier"]):
        caveats.append("Flagged as an outlier by the density check (DBSCAN): unusual profile.")

    return {"citation": "[T:peers]", **_company(t),
            "cluster_id": int(row["cluster_id"]), "cluster_label": label,
            "cluster_profile": cluster_profiles().get(label, []),
            "cluster_size": len(members), "cluster_members": members,
            "nearest_peers": [{"ticker": p, "name": universe().at[p, "name"],
                               "cluster_label": clusters().at[p, "cluster_label"]} for p in near],
            "cluster_stability": stability, "fitted": bool(row["fitted"]),
            "low_reliability": bool(row["low_reliability"]), "caveats": caveats,
            "map_position": {"pc1": _clean(row["pc1"]), "pc2": _clean(row["pc2"]), "axes": m["pc_labels"]},
            "data_as_of": str(row["data_as_of"]), "model_version": m["version"]}


# ---------------------------------------------------------------- tool 3: compare companies
def compare_companies(tickers: list[str], metric: str, years: int = 3) -> dict:
    """One ratio for several companies over their last `years` fiscal years."""
    if isinstance(tickers, str):
        tickers = [s for s in tickers.replace(",", " ").split() if s]
    ts, unknown = [], []
    for raw in tickers:          # unknown tickers are reported, the rest are still compared
        t = str(raw or "").upper().strip()
        (ts if t in universe().index else unknown).append(t)
    ts = list(dict.fromkeys(ts))
    if not ts:
        raise ToolInputError(f"None of {', '.join(unknown) or 'the tickers'} is in the analysed universe of "
                             f"{len(universe())} US-listed technology companies.")
    if len(ts) > MAX_COMPARE:
        raise ToolInputError(f"Give between 1 and {MAX_COMPARE} tickers.")
    key = str(metric).strip().lower()
    if key not in RATIOS:
        raise ToolInputError(f"Unknown metric '{metric}'. Available: {', '.join(RATIOS)}.")
    years = max(1, min(int(years), 3))      # ratios.parquet holds 3 fiscal years per company

    name, unit, direction = RATIOS[key]
    rows = []
    for t in ts:
        h = ratios()[ratios().ticker == t].tail(years)
        nm = key in {r for n in _notes(t) for r in NOT_MEANINGFUL.get(n, ())}
        rows.append({"ticker": t, "name": universe().at[t, "name"],
                     "values": [{"fiscal_year": int(fy), "fiscal_year_end": fye, "value": None if nm else _clean(v)}
                                for fy, fye, v in zip(h.fiscal_year, h.fiscal_year_end, h[key])],
                     "latest": None if nm else _clean(h[key].iloc[-1]),
                     "not_meaningful": nm})
    ranked = sorted((r for r in rows if r["latest"] is not None), key=lambda r: r["latest"],
                    reverse=direction >= 0)
    return {"citation": "[T:compare_companies]", "metric": key, "metric_name": name, "unit": unit,
            "higher_is_better": {1: True, -1: False, 0: None}[direction],
            "companies": rows, "ranking_latest": [r["ticker"] for r in ranked],
            "not_in_universe": unknown,
            "note": "Fiscal years differ between companies (different year-ends)."
                    + (f" Not in the analysed universe (no data): {', '.join(unknown)}." if unknown else "")}


# ---------------------------------------------------------------- tool 4: supervised model signal
def get_model_signal(ticker: str) -> dict:
    """The supervised model's output for the company (read from the current task's score file; the model
    runs offline). What the probability and classes mean is described by the task (contracts.TASKS)."""
    t = check_ticker(ticker)
    tk = task()
    base = {"citation": "[T:signal]", **_company(t), "task": tk["key"], "signal_name": tk["name"],
            "question": tk["question"], "prob_label": tk["prob_label"]}
    if t not in scores().index or pd.isna(scores().at[t, "prob"]):
        reason = str(scores().at[t, "reliability_reason"]).removeprefix("not scored: ") if t in scores().index else ""
        return {**base, "available": False, "is_placeholder": False,
                "model_version": scores()["model_version"].iloc[0] if len(scores()) else None,
                "message": f"No {tk['name'].lower()} for this company" + (f": {reason}." if reason else ".")}
    s = scores().loc[t]
    placeholder = str(s["model_version"]).startswith("fake")
    extra = {k: _clean(s[k]) for k in ("period_end", "score_pctile", "window_start", "realised_excess")
             if k in s.index}
    if "story_effects" in s.index and isinstance(s["story_effects"], str):
        extra["story_effects"] = json.loads(s["story_effects"])
    return {**base, "available": True,
            "probability": _clean(s["prob"]), "signal_class": s["signal_class"],
            "class_tone": tk["classes"].get(s["signal_class"], "neutral"),
            "top_drivers": json.loads(s["top_drivers"]),
            "reliability": s["reliability"], "reliability_reason": s["reliability_reason"] or "",
            "model_version": s["model_version"], "data_as_of": str(s["data_as_of"]),
            "model_evidence": None if placeholder else model_evidence(),
            "class_rule": scores_meta().get("class_rule"), **extra,
            "is_placeholder": placeholder,
            "message": ("PLACEHOLDER score (fake data for development): the supervised model is not "
                        "defined yet. Do not interpret.") if placeholder else ""}


# ---------------------------------------------------------------- tool 5: filing search
def search_filings(ticker: str, query: str, section: str | None = None, form_type: str | None = None,
                   k: int = config.TOP_K) -> dict:
    """Hybrid search over the company's latest 10-K and 10-Q (Risk Factors, MD&A). Cite passages as [P:<chunk_id>]."""
    t = check_ticker(ticker)
    if not str(query or "").strip():
        raise ToolInputError("The search query is empty.")
    if section and section not in retriever.SECTION_ALIASES:
        raise ToolInputError("section must be 'risk_factors' or 'mdna' (or omitted).")
    if form_type and form_type not in ("10-K", "10-Q"):
        raise ToolInputError("form_type must be '10-K' or '10-Q' (or omitted).")
    k = max(1, min(int(k), 10))
    res = retriever.search_filings(query, t, section=section, form_type=form_type, k=k)
    for p in res["passages"]:
        p["citation"] = f"[P:{p['chunk_id']}]"
    return res


# ---------------------------------------------------------------- registry for the agent (Phase 5)
TOOLS = {f.__name__: f for f in (get_ratios, get_peer_group, compare_companies, get_model_signal, search_filings)}

_TICKER = {"type": "string", "description": "Ticker symbol, e.g. MSFT"}
TOOL_SCHEMAS = [
    {"name": "get_ratios",
     "description": "Financial ratios (margins, growth, debt, liquidity) for the latest fiscal year plus 3-year "
                    "history, each compared with the company's peer cluster. Use for any number about the company.",
     "input_schema": {"type": "object", "properties": {"ticker": _TICKER}, "required": ["ticker"]}},
    {"name": "get_peer_group",
     "description": "The company's peer cluster (name, what makes it distinctive, members), its 5 nearest peers "
                    "and reliability caveats.",
     "input_schema": {"type": "object", "properties": {"ticker": _TICKER}, "required": ["ticker"]}},
    {"name": "compare_companies",
     "description": "Compare one ratio across up to 8 companies over up to 3 fiscal years.",
     "input_schema": {"type": "object", "properties": {
         "tickers": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_COMPARE},
         "metric": {"type": "string", "enum": list(RATIOS)},
         "years": {"type": "integer", "minimum": 1, "maximum": 3}}, "required": ["tickers", "metric"]}},
    {"name": "get_model_signal",
     "description": f"The supervised model's {task()['name'].lower()} for the company. The model answers: "
                    f"{task()['question']} Returns its probability, class, top drivers, a reliability flag and "
                    "model_evidence (how well the model did when tested). If is_placeholder is true, say the "
                    "score is a placeholder and do not interpret it.",
     "input_schema": {"type": "object", "properties": {"ticker": _TICKER}, "required": ["ticker"]}},
    {"name": "search_filings",
     "description": "Search the company's latest 10-K and 10-Q (Risk Factors and MD&A) for passages relevant to a "
                    "question. If low_confidence is true, the filings probably do not cover it: say so.",
     "input_schema": {"type": "object", "properties": {
         "ticker": _TICKER, "query": {"type": "string"},
         "section": {"type": "string", "enum": ["risk_factors", "mdna"]},
         "form_type": {"type": "string", "enum": ["10-K", "10-Q"]},
         "k": {"type": "integer", "minimum": 1, "maximum": 10}}, "required": ["ticker", "query"]}},
]


def call_tool(name: str, args: dict) -> dict:
    """Run a tool by name for the agent loop; bad input comes back as {"error": ...}, never an exception."""
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}."}
    try:
        return TOOLS[name](**(args or {}))
    except ToolInputError as e:
        return {"error": str(e)}
    except TypeError as e:          # wrong / missing arguments from the LLM
        return {"error": f"Bad arguments for {name}: {e}"}
