"""The company list the RAG layer works on.

Source of truth: data/shared/universe.csv from the unsupervised notebook (rows with status "OK...").
Until that file is delivered, the same list is read from the notebook itself: the 102 "proposal"
companies + the 2 bankruptcy test cases (UNIVERSE_CHOICE = "proposal" in the notebook).
"""
from __future__ import annotations

import io
import json
import re

import pandas as pd

import config

NOTEBOOK = config.ROOT / "ML_FinalProject_Unsupervised_v2.ipynb"
NOT_IN_PROPOSAL = {"SNOW", "XRX", "RXT"}   # in the notebook list, excluded by UNIVERSE_CHOICE="proposal"


def load_universe() -> pd.DataFrame:
    """Columns: ticker, name, role ('fit' | 'test_case'), cik (may be NA), source."""
    if config.UNIVERSE_CSV.exists():
        u = pd.read_csv(config.UNIVERSE_CSV)
        u = u[u["status"].astype(str).str.startswith("OK")].copy()
        u["cik"] = u["cik"].astype("Int64")
        u["source"] = "universe.csv"
        return u[["ticker", "name", "role", "cik", "source"]].reset_index(drop=True)

    nb = json.loads(NOTEBOOK.read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if "UNIVERSE_CSV = " in "".join(c["source"]))
    csv_text = re.search(r'UNIVERSE_CSV = """(.*?)"""', src, re.S).group(1).strip()
    u = pd.read_csv(io.StringIO(csv_text))
    u["ticker"] = u["ticker"].str.upper().str.strip()
    u = u[~u["ticker"].isin(NOT_IN_PROPOSAL)].copy()
    u["role"] = u["ticker"].map(lambda t: "test_case" if t in config.TEST_CASES else "fit")
    u["cik"] = u["ticker"].map(lambda t: (config.TEST_CASES.get(t) or {}).get("manual_cik")).astype("Int64")
    u["source"] = "notebook (universe.csv not delivered yet)"
    return u[["ticker", "name", "role", "cik", "source"]].reset_index(drop=True)
