"""Feature pipeline of the v2 supervised notebook ("will the stock beat the S&P 500 after its filing?").

Ported from Supervised Model/supervised_model_for_stock_performance_v2.ipynb (sections 2-5) so the app can
score each company's NEWEST filing, which the notebook never does (it needs 63 trading days of future
prices for the label). The formulas are the notebook's; the only change is that a filing without a label
yet is kept (excess / y = NaN) instead of dropped. scripts/score_outperform.py checks that this port
rebuilds the notebook's dataset and reproduces its holdout AUC before it writes any scores.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HORIZON = 63            # trading days in the label window
PURGE_DAYS = 95
PRICE_START = "2008-01-01"
HOLDOUT_START = pd.Timestamp("2023-01-01")
SEED = 42

# the notebook's 61 training tickers (section 1)
V2_TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "ORCL", "ADBE", "CRM", "INTC", "AMD",
              "CSCO", "IBM", "QCOM", "TXN", "AVGO", "MU", "AMAT", "LRCX", "KLAC", "NOW", "INTU",
              "ADSK", "ANSS", "CDNS", "SNPS", "FTNT", "PANW", "WDAY", "TEAM", "DDOG", "ZS", "OKTA",
              "NET", "SNOW", "TWLO", "AKAM", "CTSH", "EPAM", "GDDY", "VRSN", "FFIV", "NTAP", "WDC",
              "STX", "HPQ", "DELL", "JNPR", "ANET", "MCHP", "ON", "NXPI", "ADI", "SWKS", "QRVO",
              "TER", "ENPH", "TYL", "PAYC", "PTC", "MANH"]

FLOW = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
    "gross_profit": ["GrossProfit"],
    "cost_rev": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "op_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "rnd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "buyback": ["PaymentsForRepurchaseOfCommonStock"],
}
INSTANT = {
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "liab_and_equity": ["LiabilitiesAndStockholdersEquity"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "cur_assets": ["AssetsCurrent"],
    "cur_liab": ["LiabilitiesCurrent"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
}
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
CORE = ["revenue", "net_income", "assets", "equity"]

STORIES = {
    "Quality": ["gross_margin", "op_margin", "fcf_margin", "roa", "accruals", "liab_to_assets", "current_ratio",
                "cash_to_assets", "rnd_intensity", "sbc_to_rev", "share_chg_yoy", "f_score"],
    "Growth & surprise": ["rev_yoy", "rev_accel", "op_margin_chg", "sue", "filing_reaction"],
    "Value": ["sales_to_price", "earnings_yield", "fcf_yield", "book_to_price", "log_mcap"],
    "Market behaviour": ["mom_12_1", "ret_1m", "vol_3m", "beta_1y", "dist_52w_high"],
}
STORY_OF = {f: s for s, fs in STORIES.items() for f in fs}
FEATS = [f for fs in STORIES.values() for f in fs]

# plain-language names for the drivers shown in the app (unit: how to format the raw value)
FEATURE_LABELS = {
    "gross_margin": ("Gross margin", "pct"), "op_margin": ("Operating margin", "pct"),
    "fcf_margin": ("Free-cash-flow margin", "pct"), "roa": ("Return on assets (annualised)", "pct"),
    "accruals": ("Accruals (profit not backed by cash)", "pct"), "liab_to_assets": ("Liabilities / assets", "pct"),
    "current_ratio": ("Current ratio", "x"), "cash_to_assets": ("Cash / assets", "pct"),
    "rnd_intensity": ("R&D / revenue", "pct"), "sbc_to_rev": ("Stock comp / revenue", "pct"),
    "share_chg_yoy": ("Share count change (YoY)", "pct"), "f_score": ("Piotroski F-score", "num"),
    "rev_yoy": ("Revenue growth (YoY)", "pct"), "rev_accel": ("Revenue growth acceleration", "pct"),
    "op_margin_chg": ("Operating margin change (YoY)", "pct"), "sue": ("Earnings surprise (SUE)", "num"),
    "filing_reaction": ("Price reaction to the filing vs SPY", "pct"),
    "sales_to_price": ("Sales / market cap", "x"), "earnings_yield": ("Earnings yield (E/P)", "pct"),
    "fcf_yield": ("Free-cash-flow yield", "pct"), "book_to_price": ("Book / market cap", "x"),
    "log_mcap": ("Company size (market cap)", "mcap"),
    "mom_12_1": ("12-month momentum vs SPY", "pct"), "ret_1m": ("Last-month return vs SPY", "pct"),
    "vol_3m": ("Volatility (3 months)", "pct"), "beta_1y": ("Beta vs SPY", "num"),
    "dist_52w_high": ("Distance from 52-week high", "pct"),
}

# the setting the notebook's walk-forward CV chose for "Boosted trees" (section 7, best mean AUC of the ladder)
GBM_PARAMS = {"max_depth": 1, "lr": 0.05, "n_trees": 100}


# ====================================================================== SEC facts
def sec_get(url: str, ua: str) -> dict:
    r = requests.get(url, headers={"User-Agent": ua}, timeout=30)
    r.raise_for_status()
    time.sleep(0.12)                                   # SEC limit: 10 requests per second
    return r.json()


def get_facts(ticker: str, cik: int, caches: list[Path], ua: str | None) -> dict | None:
    """companyfacts JSON from the first cache that has it; else downloaded into caches[-1] (None if no ua)."""
    for c in caches:
        f = c / f"{ticker}.json.gz"
        if f.exists():
            return json.loads(gzip.decompress(f.read_bytes()))
    if not ua:
        return None
    facts = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json", ua)
    caches[-1].mkdir(parents=True, exist_ok=True)
    (caches[-1] / f"{ticker}.json.gz").write_bytes(gzip.compress(json.dumps(facts).encode()))
    return facts


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"prio": pd.Series(dtype=int), "start": pd.Series(dtype="datetime64[ns]"),
                         "end": pd.Series(dtype="datetime64[ns]"), "val": pd.Series(dtype=float),
                         "filed": pd.Series(dtype="datetime64[ns]")})


def collect(gaap: dict, tags: list[str], unit: str = "USD") -> pd.DataFrame:
    rows = []
    for prio, tag in enumerate(tags):
        for f in gaap.get(tag, {}).get("units", {}).get(unit, []):
            if f.get("form") in ("10-K", "10-Q", "10-K/A", "10-Q/A"):
                rows.append({"prio": prio, "start": f.get("start"), "end": f["end"], "val": f["val"],
                             "filed": f["filed"]})
    if not rows:
        return _empty()
    d = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c])
    return d.sort_values(["prio", "filed"]).drop_duplicates(["start", "end"], keep="first")


def flow_to_quarterly(d: pd.DataFrame) -> pd.DataFrame:
    empty = pd.DataFrame({"end": pd.Series(dtype="datetime64[ns]"), "val": pd.Series(dtype=float),
                          "filed": pd.Series(dtype="datetime64[ns]")})
    d = d.dropna(subset=["start"]).copy()
    if d.empty:
        return empty
    d["days"] = (d["end"] - d["start"]).dt.days
    d = d[d["days"].between(75, 105) | d["days"].between(165, 195) |
          d["days"].between(255, 285) | d["days"].between(345, 380)].copy()
    if d.empty:
        return empty
    d["rung"] = (d["days"] / 91.3).round().astype(int)
    out = []
    for _, g in d.groupby("start"):
        prev_val, prev_rung = 0.0, 0
        for r in g.sort_values("end").itertuples():
            if r.rung == prev_rung + 1:
                out.append((r.end, r.val - prev_val, r.filed))
            prev_val, prev_rung = r.val, r.rung
    if not out:
        return empty
    return pd.DataFrame(out, columns=["end", "val", "filed"]).sort_values("filed").drop_duplicates("end")


def shares_quarterly(gaap: dict):
    d = collect(gaap, SHARES, unit="shares").dropna(subset=["start"])
    if d.empty:
        return None, None
    d["days"] = (d["end"] - d["start"]).dt.days
    d = d.sort_values(["days", "prio", "filed"]).drop_duplicates("end").set_index("end").sort_index()
    return d["val"], d["filed"]


def quarterly_table(facts: dict) -> pd.DataFrame:
    gaap = facts["facts"].get("us-gaap", {})
    vals, filed = {}, {}
    for name, tags in FLOW.items():
        q = flow_to_quarterly(collect(gaap, tags))
        if len(q):
            vals[name] = q.set_index("end")["val"]; filed[name] = q.set_index("end")["filed"]
    for name, tags in INSTANT.items():
        d = collect(gaap, tags)
        if len(d):
            d = d.sort_values("filed").drop_duplicates("end").set_index("end")
            vals[name] = d["val"]; filed[name] = d["filed"]
    sh, sh_f = shares_quarterly(gaap)
    if sh is not None:
        vals["shares"], filed["shares"] = sh, sh_f
    if any(c not in vals for c in CORE):
        return pd.DataFrame()
    q, F = pd.DataFrame(vals).sort_index(), pd.DataFrame(filed).sort_index()
    q = q[q[CORE].notna().all(axis=1)].copy()
    F = F.loc[q.index]
    q["filed"] = F[["revenue", "net_income"]].max(axis=1)     # the quarter is public when revenue + NI are
    for c in q.columns.drop("filed"):
        if c in F:
            q.loc[F[c] > q["filed"], c] = np.nan               # numbers published later are blanked
    q = q.dropna(subset=CORE)
    for c in ("rnd", "debt", "capex", "sbc", "buyback"):
        q[c] = q[c].fillna(0.0) if c in q else 0.0
    return q


# ====================================================================== features
def lag(s: pd.Series, days: int, tol: int = 20) -> pd.Series:
    src = s.dropna()
    src = src[~src.index.duplicated()]
    if src.empty:
        return pd.Series(np.nan, index=s.index)
    prior = src.reindex(s.index - pd.Timedelta(days=days), method="nearest", tolerance=pd.Timedelta(days=tol))
    prior.index = s.index
    return prior


def lag_1y(s):
    return lag(s, 364)


def ttm(s):
    return s + lag(s, 91) + lag(s, 182) + lag(s, 273)


def fundamentals_features(q: pd.DataFrame) -> pd.DataFrame:
    g = lambda c: q[c] if c in q else pd.Series(np.nan, index=q.index)  # noqa: E731
    rev, ni, assets = q["revenue"], q["net_income"], q["assets"]
    liabilities = g("liabilities").fillna(g("liab_and_equity") - q["equity"])
    gross_profit = g("gross_profit").fillna(rev - g("cost_rev"))
    ocf, fcf = g("ocf"), g("ocf") - g("capex")
    f = pd.DataFrame(index=q.index)
    f["gross_margin"] = gross_profit / rev
    f["op_margin"] = g("op_income") / rev
    f["fcf_margin"] = fcf / rev
    f["roa"] = ni * 4 / assets
    f["accruals"] = (ni - ocf) / assets
    f["liab_to_assets"] = liabilities / assets
    f["current_ratio"] = g("cur_assets") / g("cur_liab")
    f["cash_to_assets"] = g("cash") / assets
    f["rnd_intensity"] = g("rnd") / rev
    f["sbc_to_rev"] = g("sbc") / rev
    f["share_chg_yoy"] = g("shares") / lag_1y(g("shares")) - 1
    roa_q, lev, cr, turn = ni / assets, g("debt") / assets, f["current_ratio"], rev / assets
    checks = [roa_q > 0, ocf > 0, roa_q > lag_1y(roa_q), ocf > ni,
              lev <= lag_1y(lev), cr > lag_1y(cr), g("shares") <= lag_1y(g("shares")),
              f["gross_margin"] > lag_1y(f["gross_margin"]), turn > lag_1y(turn)]
    f["f_score"] = sum(c.astype(int) for c in checks)
    rev_prev = lag_1y(rev)
    f["rev_yoy"] = rev / rev_prev.where(rev_prev > 0) - 1
    f["rev_accel"] = f["rev_yoy"] - lag(f["rev_yoy"], 91)
    f["op_margin_chg"] = f["op_margin"] - lag_1y(f["op_margin"])
    seasonal = ni - lag_1y(ni)
    f["sue"] = seasonal / seasonal.rolling(8, min_periods=4).std().shift(1)
    f["_rev_ttm"], f["_ni_ttm"], f["_fcf_ttm"] = ttm(rev), ttm(ni), ttm(fcf)
    f["_equity"], f["_shares"] = q["equity"], g("shares")
    f["period_end"], f["filed"] = q.index, q["filed"]
    return f.replace([np.inf, -np.inf], np.nan)


def market_features_and_label(f: pd.DataFrame, frame: pd.DataFrame, splits: pd.Series,
                              horizon: int = HORIZON, require_label: bool = True) -> pd.DataFrame:
    """As the notebook, plus require_label=False: keep filings whose 63-day window is not over yet
    (excess = NaN) and, for a filing after the last price, filing_reaction = NaN."""
    idx = frame.index
    adj, close, spy = frame["adj"].values, frame["close"].values, frame["spy"].values
    r_s, r_m = np.diff(np.log(adj)), np.diff(np.log(spy))
    rel = lambda a, b: (adj[a] / adj[b] - 1) - (spy[a] / spy[b] - 1)  # noqa: E731
    rows = []
    for _, r in f.iterrows():
        pos = idx.searchsorted(r["filed"], side="right")
        pb = idx.searchsorted(r["filed"], side="left") - 1
        labelled = pos + horizon < len(idx)
        if pb < 260 or (require_label and not labelled):
            continue
        rs, rm = r_s[pb - 252:pb], r_m[pb - 252:pb]
        raw_price = close[pb] * splits[splits.index > idx[pb]].prod()
        row = r.drop(labels=["_shares"]).to_dict()
        row.update(
            mom_12_1=rel(pb - 21, pb - 252),
            ret_1m=rel(pb, pb - 21),
            vol_3m=r_s[pb - 63:pb].std() * np.sqrt(252),
            beta_1y=np.cov(rs, rm)[0, 1] / np.var(rm, ddof=1),
            dist_52w_high=adj[pb] / adj[pb - 252:pb + 1].max() - 1,
            filing_reaction=rel(pos, pb) if pos < len(idx) else np.nan,
            mcap=raw_price * r["_shares"],
            entry_date=idx[pos] if pos < len(idx) else pd.NaT,
            excess=((adj[pos + horizon] / adj[pos] - 1) - (spy[pos + horizon] / spy[pos] - 1)) if labelled else np.nan,
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["y"] = np.where(out["excess"].notna(), (out["excess"] > 0).astype(float), np.nan)
    return out


def finish(raw: pd.DataFrame) -> pd.DataFrame:
    """Notebook section 4: value features from TTM fundamentals and market cap, then the cleaning rules."""
    df = raw.copy()
    df["sales_to_price"] = df["_rev_ttm"] / df["mcap"]
    df["earnings_yield"] = df["_ni_ttm"] / df["mcap"]
    df["fcf_yield"] = df["_fcf_ttm"] / df["mcap"]
    df["book_to_price"] = df["_equity"] / df["mcap"]
    df["log_mcap"] = np.log(df["mcap"].where(df["mcap"] > 0))
    df = df.replace([np.inf, -np.inf], np.nan)
    df["lag_days"] = (df["filed"] - df["period_end"]).dt.days
    df = df[df["lag_days"].between(10, 120)]
    df = df.sort_values("period_end").drop_duplicates(["ticker", "filed"], keep="last")
    return df.sort_values("filed").reset_index(drop=True)


def peer_rank(d: pd.DataFrame, feats: list[str] = FEATS, window_days: int = 91, min_peers: int = 10) -> pd.DataFrame:
    """Percentile rank of each value among filings in the previous `window_days` (notebook section 5)."""
    X, t = d[feats].to_numpy(float), d["filed"].to_numpy()
    out = np.full_like(X, np.nan)
    w = np.timedelta64(window_days, "D")
    for i in range(len(d)):
        m = (t > t[i] - w) & (t <= t[i])
        if m.sum() < min_peers:
            continue
        P, x = X[m], X[i]
        n = (~np.isnan(P)).sum(0)
        r = ((P < x).sum(0) + 0.5 * (P == x).sum(0)) / np.maximum(n, 1)
        out[i] = np.where(np.isnan(x) | (n < min_peers), np.nan, r)
    return pd.DataFrame(out, columns=feats, index=d.index)


def rank_against(pool: pd.DataFrame, row: pd.Series, feats: list[str] = FEATS, window_days: int = 91,
                 min_peers: int = 10) -> pd.Series:
    """Peer rank of one filing against `pool` filings in the 91 days up to it (the filing itself included),
    computed exactly as peer_rank does for a filing inside the dataset."""
    t = row["filed"]
    m = (pool["filed"] > t - pd.Timedelta(days=window_days)) & (pool["filed"] <= t)
    P = np.vstack([pool.loc[m, feats].to_numpy(float), row[feats].to_numpy(float)[None, :]])
    if len(P) < min_peers:
        return pd.Series(np.nan, index=feats)
    x = P[-1]
    n = (~np.isnan(P)).sum(0)
    r = ((P < x).sum(0) + 0.5 * (P == x).sum(0)) / np.maximum(n, 1)
    return pd.Series(np.where(np.isnan(x) | (n < min_peers), np.nan, r), index=feats)


def to_X(R: pd.DataFrame) -> np.ndarray:
    """Centred ranks in [-0.5, 0.5], missing = 0.5 (the middle), as in the notebook."""
    return (R[FEATS].fillna(0.5) - 0.5).to_numpy(np.float32)


def make_gbm(params: dict = GBM_PARAMS):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=params["max_depth"], learning_rate=params["lr"],
                                          max_iter=params["n_trees"], min_samples_leaf=50, l2_regularization=1.0,
                                          early_stopping=False, random_state=SEED)
