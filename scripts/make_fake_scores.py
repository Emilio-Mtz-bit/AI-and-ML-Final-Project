"""Write a placeholder data/shared/scores.parquet until the supervised model delivers the real one.

Every row has model_version = "fake_v0", so the app and the memo can show that the scores are fake.
Values are deterministic (seeded by ticker). The demo cases are set by hand so the workflow can be
tested on the scenarios from the plan: MSFT healthy, WOLF/LAZR high distress, NVDA low reliability,
INTC elevated.

Tickers come from data/shared/universe.csv if it exists, otherwise from the universe list in the
unsupervised notebook (the 102 "proposal" companies + the 2 bankruptcy test cases).

Usage:  .venv-rag/bin/python scripts/make_fake_scores.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from contracts import validate_scores  # noqa: E402
from rag.universe import load_universe  # noqa: E402


FEATURES = ["op_margin", "fcf_margin", "rev_growth", "debt_to_assets", "current_ratio",
            "interest_coverage", "roa", "gross_margin"]

HAND_SET = {   # ticker: (prob, reliability_flag, reliability_reason)
    "MSFT": (0.02, "ok", ""),
    "NVDA": (0.03, "low", "fake: margins and growth outside the training range"),
    "INTC": (0.18, "ok", ""),
    "WOLF": (0.71, "ok", ""),
    "LAZR": (0.64, "low", "fake: negative equity outside the training range"),
}


def load_tickers() -> pd.DataFrame:
    u = load_universe()
    return u[["ticker"]].assign(data_as_of="unknown")


def seeded_rng(ticker: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(ticker.encode()).hexdigest()[:8], 16))


def distress_class(p: float) -> str:   # placeholder cut-offs; the supervised owner sets the real ones
    return "Low" if p < 0.10 else ("Elevated" if p < 0.30 else "High")


def fake_row(ticker: str, data_as_of: str) -> dict:
    rng = seeded_rng(ticker)
    if ticker in HAND_SET:
        prob, flag, reason = HAND_SET[ticker]
    else:
        prob = float(np.clip(rng.beta(1.2, 14), 0.005, 0.95))
        low = rng.random() < 0.10
        flag, reason = ("low", "fake: some ratios outside the training range") if low else ("ok", "")
    feats = rng.choice(FEATURES, size=3, replace=False)
    drivers = [{"feature": f, "value": round(float(rng.normal(0, 1)), 2),
                "effect": "up" if rng.random() < (0.3 + prob) else "down"} for f in feats]
    return {
        "ticker": ticker,
        "distress_prob": round(prob, 3),
        "distress_class": distress_class(prob),
        "top_drivers": json.dumps(drivers),
        "reliability_flag": flag,
        "reliability_reason": reason,
        "model_version": "fake_v0",
        "data_as_of": data_as_of,
    }


def main() -> None:
    out = config.SCORES_PARQUET
    if out.exists():
        existing = pd.read_parquet(out)
        if not (existing.get("model_version") == "fake_v0").all():
            sys.exit(f"{out} holds real scores (model_version != fake_v0); not overwriting it.")

    tickers = load_tickers()
    scores = pd.DataFrame([fake_row(t, d) for t, d in zip(tickers["ticker"], tickers["data_as_of"])])

    problems = validate_scores(scores, "distress")
    if problems:
        sys.exit("Fake scores break the contract:\n" + "\n".join(problems))

    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out, index=False)
    print(f"Saved {out.relative_to(config.ROOT)}: {len(scores)} rows (model_version=fake_v0)")
    print(scores["distress_class"].value_counts().to_string())
    print(scores[scores["ticker"].isin(HAND_SET)].to_string(index=False))


if __name__ == "__main__":
    main()
