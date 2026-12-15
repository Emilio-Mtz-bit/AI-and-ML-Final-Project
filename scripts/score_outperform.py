"""Score every company's newest filing with the v2 supervised model ("will the stock beat the S&P 500?").

Writes data/shared/scores_outperform.parquet (contracts.SIGNAL_COLUMNS + extras) and a .meta.json sidecar
with the model's evidence, which the app, the memo and the agent read. Runs offline, like the other models.

Steps
  1. Training data = the notebook's own cached dataset (Supervised Model/dataset_v2_clean.csv), cleaned and
     peer-ranked exactly as the notebook does. CHECK: retraining on the development years must reproduce the
     notebook's boosted-trees holdout AUC, or the script stops (the port would not be faithful).
  2. Final model = boosted trees with the setting the notebook's walk-forward CV chose, trained on ALL
     labelled filings (development + holdout), as one does once a model is chosen.
  3. Peer pool = the 61 notebook companies' filings rebuilt from the cached SEC facts and prices, now
     including the newest filings that have no label yet. CHECK: rebuilt labelled rows must match the
     notebook's dataset.
  4. Each universe company's newest filing (test cases: newest before their bankruptcy date) is built the same
     way (SEC facts + prices downloaded for companies outside the notebook's list), ranked against the peer
     pool filings of the previous 91 days, and scored.
  5. Class = where the score falls among the pool's filings of the previous 12 months: top 10% "Likely to
     outperform", bottom 10% "Likely to underperform", else "Neutral" (the notebook's top/bottom-10% rule).
     Drivers = the 3 features that move this company's log-odds most versus a median peer (the trees are
     depth-1 stumps, so the model is a sum of one-feature effects and this split is exact).

Usage:  .venv-rag/bin/python scripts/score_outperform.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from contracts import task, validate_scores  # noqa: E402
from supervised import outperform as O  # noqa: E402

TASK = "outperform_spy"
SUP_DIR = ROOT / "Supervised Model"
V2_CACHE = SUP_DIR / "cache_v2"                  # the notebook's downloads (read only)
MY_CACHE = config.SUPERVISED_CACHE               # downloads for companies outside the notebook's list
NOTEBOOK_CSV = SUP_DIR / "dataset_v2_clean.csv"
MODEL_VERSION = "outperform_gbm_v2"
NOTEBOOK_HOLDOUT_AUC = 0.5268                    # printed by the notebook (section 8), 4 decimals
TOP, BOTTOM = 0.90, 0.10                         # class cut-offs (percentile of the score among recent filings)
REF_DAYS = 365
MAX_MISSING = 8                                  # of 27 features; more -> reliability "low"
STALE_DAYS = 200                                 # newest filing older than this (not a test case) -> "low"
CLASSES = list(task(TASK)["classes"])            # [outperform, neutral, underperform]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- prices
def load_v2_prices() -> dict:
    sj = json.loads((V2_CACHE / "splits.json").read_text())
    return {"adj": pd.read_csv(V2_CACHE / "prices_adj.csv", index_col=0, parse_dates=True),
            "close": pd.read_csv(V2_CACHE / "prices_close.csv", index_col=0, parse_dates=True),
            "splits": {t: pd.Series(list(v.values()), index=pd.to_datetime(list(v.keys())), dtype=float)
                       for t, v in sj.items()}}


def load_new_prices(tickers: list[str]) -> dict:
    """Prices for companies outside the notebook's list (cached in data/cache/supervised/)."""
    fa, fc, fs = MY_CACHE / "prices_adj.csv", MY_CACHE / "prices_close.csv", MY_CACHE / "splits.json"
    have = set(pd.read_csv(fa, nrows=0).columns) if fa.exists() else set()
    if not fa.exists() or not set(tickers) <= have:
        import yfinance as yf
        log(f"Downloading prices for {len(tickers)} companies (+SPY) from Yahoo Finance...")
        raw = yf.download(tickers + ["SPY"], start=O.PRICE_START, auto_adjust=False, progress=False)
        splits = {}
        for t in tickers:
            try:
                s = yf.Ticker(t).splits
                s.index = s.index.tz_localize(None).normalize()
                splits[t] = s[s > 0]
            except Exception:  # noqa: BLE001 - a missing split history = no splits
                splits[t] = pd.Series(dtype=float)
        MY_CACHE.mkdir(parents=True, exist_ok=True)
        raw["Adj Close"].to_csv(fa); raw["Close"].to_csv(fc)
        fs.write_text(json.dumps({t: {str(d.date()): float(v) for d, v in s.items()} for t, s in splits.items()}))
    sj = json.loads(fs.read_text())
    return {"adj": pd.read_csv(fa, index_col=0, parse_dates=True),
            "close": pd.read_csv(fc, index_col=0, parse_dates=True),
            "splits": {t: pd.Series(list(v.values()), index=pd.to_datetime(list(v.keys())), dtype=float)
                       for t, v in sj.items()}}


# ---------------------------------------------------------------- one company's filings
def company_rows(t: str, cik, px: dict, ua: str | None) -> tuple[pd.DataFrame, str]:
    facts = O.get_facts(t, cik, [V2_CACHE, MY_CACHE / "facts"], ua)
    if facts is None:
        return pd.DataFrame(), "no SEC facts"
    q = O.quarterly_table(facts)
    if len(q) < 8:
        return pd.DataFrame(), "too little SEC data"
    if t not in px["adj"] or px["adj"][t].dropna().empty:
        return pd.DataFrame(), "no prices (delisted or ticker changed)"
    frame = pd.DataFrame({"adj": px["adj"][t], "close": px["close"][t], "spy": px["adj"]["SPY"]}).dropna()
    d = O.market_features_and_label(O.fundamentals_features(q), frame, px["splits"].get(t, pd.Series(dtype=float)),
                                    require_label=False)
    if d.empty:
        return d, "no filing with a year of price history"
    d.insert(0, "ticker", t)
    return d, f"{len(d)} filings"


# ---------------------------------------------------------------- drivers
def contributions(model, x: np.ndarray) -> np.ndarray:
    """Change in log-odds from each feature versus a median peer (centred rank 0). Exact for depth-1 trees."""
    base = model.decision_function(x[None, :])[0]
    X0 = np.repeat(x[None, :], len(x), axis=0)
    X0[np.arange(len(x)), np.arange(len(x))] = 0.0
    return base - model.decision_function(X0)


def fmt_value(v, unit: str) -> str | None:
    if v is None or pd.isna(v):
        return None
    if unit == "pct":
        return f"{v * 100:.1f}%"
    if unit == "x":
        return f"{v:.2f}x"
    if unit == "mcap":
        return f"${np.exp(v) / 1e9:,.1f}B"
    return f"{v:.2f}"


def main() -> None:
    try:
        ua = config.sec_identity()
    except RuntimeError:
        ua = None
    uni = pd.read_csv(config.UNIVERSE_CSV)
    uni = uni[uni["status"].str.startswith("OK")]

    # ---- 1. training data + reproduction check
    raw = pd.read_csv(NOTEBOOK_CSV, parse_dates=["filed", "period_end", "entry_date"])
    train = O.finish(raw)
    R = O.peer_rank(train)
    train = train[R.notna().any(axis=1)].reset_index(drop=True)
    R = O.peer_rank(train)
    X, y = O.to_X(R), train["y"].to_numpy()
    dev = (train["filed"] < O.HOLDOUT_START - pd.Timedelta(days=O.PURGE_DAYS)).to_numpy()
    hold = (train["filed"] >= O.HOLDOUT_START).to_numpy()
    check_auc = roc_auc_score(y[hold], O.make_gbm().fit(X[dev], y[dev]).predict_proba(X[hold])[:, 1])
    log(f"Reproduction check: holdout AUC {check_auc:.4f} (notebook {NOTEBOOK_HOLDOUT_AUC})")
    if abs(check_auc - NOTEBOOK_HOLDOUT_AUC) > 5e-4:
        sys.exit("The port does not reproduce the notebook's holdout AUC; not writing scores.")

    # ---- 2. final model on every labelled filing
    model = O.make_gbm().fit(X, y)
    train_tickers = sorted(train["ticker"].unique())
    log(f"Final model: boosted trees {O.GBM_PARAMS}, {len(train)} filings of {len(train_tickers)} companies, "
        f"{train['filed'].min().date()} to {train['filed'].max().date()}")

    # ---- 3. peer pool (notebook companies, newest filings included) + rebuild check
    px2 = load_v2_prices()
    pool_parts = []
    for t in O.V2_TICKERS:
        cik = uni.set_index("ticker")["cik"].get(t)
        d, _ = company_rows(t, cik, px2, None)            # notebook cache only; tickers it skipped stay out
        if len(d):
            pool_parts.append(d)
    pool = O.finish(pd.concat(pool_parts, ignore_index=True))
    key = ["ticker", "filed"]
    both = pool.merge(train[key + O.FEATS + ["excess"]], on=key, suffixes=("", "_nb"))
    close = np.mean([np.allclose(both[f].astype(float), both[f + "_nb"].astype(float), equal_nan=True, rtol=1e-6)
                     for f in O.FEATS + ["excess"]])
    log(f"Rebuild check: {len(both)} of {len(train)} notebook filings rebuilt; "
        f"{close:.0%} of feature columns identical")
    if len(both) < 0.98 * len(train) or close < 1:
        sys.exit("Rebuilt features differ from the notebook's dataset; not writing scores.")
    pool_R = O.peer_rank(pool)
    pool_score = pd.Series(model.predict_proba(O.to_X(pool_R))[:, 1], index=pool.index)
    log(f"Peer pool: {len(pool)} filings, newest {pool['filed'].max().date()} "
        f"({int(pool['excess'].isna().sum())} without a label yet)")

    # ---- 4. newest filing of every universe company
    others = [t for t in uni["ticker"] if t not in O.V2_TICKERS]
    pxn = load_new_prices(others)
    rows, status = [], {}
    for _, u in uni.iterrows():
        t = u["ticker"]
        if t in O.V2_TICKERS:
            d = pool[pool["ticker"] == t]
            status[t] = f"{len(d)} filings" if len(d) else "not in the notebook's data"
        else:
            d, status[t] = company_rows(t, u["cik"], pxn, ua)
            d = O.finish(d) if len(d) else d
        cutoff = config.TEST_CASES.get(t, {}).get("filed_before")
        if len(d) and cutoff:
            d = d[d["filed"] < pd.Timestamp(cutoff)]
            if not len(d):
                status[t] = (f"no filing before the test-case date {cutoff} with a year of price history "
                             "(Yahoo Finance only has the shares traded after the bankruptcy)")
        elif cutoff and status[t].startswith("no filing with"):
            status[t] += " (Yahoo Finance only has the shares traded after the bankruptcy)"
        if not len(d):
            rows.append({"ticker": t, "reason": status[t], "in_training_set": t in train_tickers})
            continue
        r = d.sort_values("filed").iloc[-1]
        peers = pool[pool["ticker"] != t]
        ranks = O.rank_against(peers, r)
        x = O.to_X(ranks.to_frame().T)[0]
        p = float(model.predict_proba(x[None, :])[0, 1])
        ref = pool_score[(pool["filed"] > r["filed"] - pd.Timedelta(days=REF_DAYS)) & (pool["filed"] <= r["filed"])]
        pct = float((ref < p).mean() + 0.5 * (ref == p).mean())
        cls = CLASSES[0] if pct >= TOP else CLASSES[2] if pct <= BOTTOM else CLASSES[1]
        contrib = pd.Series(contributions(model, x), index=O.FEATS)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:3]
        drivers = [{"feature": f, "label": O.FEATURE_LABELS[f][0], "story": O.STORY_OF[f],
                    "value": fmt_value(r[f], O.FEATURE_LABELS[f][1]),
                    "peer_percentile": None if pd.isna(ranks[f]) else round(float(ranks[f]) * 100),
                    "effect": "up" if c > 0 else "down"} for f, c in top.items() if abs(c) > 1e-9]
        stories = {s: round(float(contrib[fs].sum()), 4) for s, fs in O.STORIES.items()}
        n_missing = int(ranks.isna().sum())
        reasons = []
        if t not in train_tickers:
            reasons.append("company not in the model's training data (scored against the training companies as peers)")
        if n_missing > MAX_MISSING:
            reasons.append(f"{n_missing} of {len(O.FEATS)} features missing (set to the peer median)")
        if not cutoff and (pd.Timestamp.today() - r["filed"]).days > STALE_DAYS:
            reasons.append(f"newest usable filing is from {r['filed'].date()}")
        rows.append({
            "ticker": t, "prob": round(p, 4), "signal_class": cls, "top_drivers": json.dumps(drivers),
            "reliability": "low" if reasons else "ok", "reliability_reason": "; ".join(reasons),
            "model_version": MODEL_VERSION, "data_as_of": str(r["filed"].date()),
            "period_end": str(r["period_end"].date()), "score_pctile": round(pct * 100),
            "story_effects": json.dumps(stories), "features_missing": n_missing,
            "in_training_set": t in train_tickers,
            "window_start": None if pd.isna(r["entry_date"]) else str(pd.Timestamp(r["entry_date"]).date()),
            "realised_excess": None if pd.isna(r["excess"]) else round(float(r["excess"]), 4),
            "reason": "",
        })

    out = pd.DataFrame(rows)
    missing = out["prob"].isna()
    out.loc[missing, ["signal_class", "top_drivers", "reliability", "model_version", "data_as_of"]] = \
        ["", "[]", "low", MODEL_VERSION, ""]
    out.loc[missing, "reliability_reason"] = "not scored: " + out.loc[missing, "reason"]
    out = out.drop(columns="reason")
    for c in ("prob", "score_pctile", "realised_excess", "features_missing"):
        out[c] = out[c].astype(float)
    problems = validate_scores(out, TASK)
    if problems:
        sys.exit("Scores break the contract:\n" + "\n".join(problems))

    # ---- 5. evidence for the app (numbers from the notebook's saved outputs)
    sys.path.insert(0, str(ROOT / "app"))
    import evaluation  # noqa: E402
    sup = evaluation.supervised_results() or {}
    sb = sup.get("scoreboard")
    nb = sb.loc["Boosted trees"].to_dict() if sb is not None and "Boosted trees" in sb.index else {}
    meta = {
        "model_version": MODEL_VERSION, "task": TASK,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": f"Gradient-boosted trees (depth-1 stumps), {O.GBM_PARAMS['n_trees']} trees, learning rate "
                 f"{O.GBM_PARAMS['lr']}: the setting the notebook's walk-forward CV chose",
        "notebook": str(config.SUPERVISED_NOTEBOOK.relative_to(ROOT)),
        "training": {"filings": int(len(train)), "companies": len(train_tickers),
                     "from": str(train["filed"].min().date()), "to": str(train["filed"].max().date())},
        "evidence": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in nb.items()},
        "reproduced_holdout_auc": round(float(check_auc), 4),
        "class_rule": f"score percentile among the training companies' filings of the previous {REF_DAYS} days: "
                      f">= {TOP:.0%} '{CLASSES[0]}', <= {BOTTOM:.0%} '{CLASSES[2]}', else '{CLASSES[1]}'",
        "horizon_trading_days": O.HORIZON, "benchmark": "SPY (S&P 500, total return)",
    }
    path = config.scores_path(TASK)
    out.to_parquet(path, index=False)
    config.scores_meta_path(TASK).write_text(json.dumps(meta, indent=1))
    log(f"\nSaved {path.relative_to(ROOT)}: {len(out)} companies, {int((~missing).sum())} scored")
    log(out["signal_class"].replace("", "(not scored)").value_counts().to_string())
    log(f"reliability low: {int((out['reliability'] == 'low').sum())}")
    if missing.any():
        log("Not scored: " + "; ".join(f"{t} ({r})" for t, r in zip(out.loc[missing, "ticker"],
                                                                   out.loc[missing, "reliability_reason"])))
    show = out[out["ticker"].isin(["MSFT", "NVDA", "INTC", "AAPL", "WOLF", "LAZR", "PLTR"])]
    log(show[["ticker", "prob", "signal_class", "score_pctile", "data_as_of", "reliability"]].to_string(index=False))


if __name__ == "__main__":
    main()
