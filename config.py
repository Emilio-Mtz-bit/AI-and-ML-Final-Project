"""Shared settings for the RAG + agent layer: paths, model names, retrieval constants.

Change values here, not inside the modules, so every script uses the same settings.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------- paths
DATA = ROOT / "data"
SHARED = DATA / "shared"                     # files delivered by teammates (see contracts.py)
UNIVERSE_CSV = SHARED / "universe.csv"
RATIOS_PARQUET = SHARED / "ratios.parquet"
CLUSTERS_PARQUET = SHARED / "clusters.parquet"
PEER_MODEL = SHARED / "peer_model.joblib"

# ---------------------------------------------------------------- supervised model (swappable)
# Which supervised task the app shows: a key of contracts.TASKS.
#   "outperform_spy": will the stock beat the S&P 500 after its filing (v2 notebook, scripts/score_outperform.py)
#   "distress":       the original credit-risk idea (placeholder scores, scripts/make_fake_scores.py)
SUPERVISED_TASK = "outperform_spy"


def scores_path(task_name: str | None = None) -> Path:
    from contracts import TASKS
    return SHARED / TASKS[task_name or SUPERVISED_TASK]["file"]


def scores_meta_path(task_name: str | None = None) -> Path:
    """Optional sidecar with the model's evidence (AUCs, training data, cut-offs), written by the scoring script."""
    return scores_path(task_name).with_suffix(".meta.json")


SCORES_PARQUET = SHARED / "scores.parquet"   # the "distress" task's placeholder file (make_fake_scores.py)
SUPERVISED_CACHE = DATA / "cache" / "supervised"   # SEC facts + prices for companies outside the v2 cache
# the supervised teammate's executed notebook: the "How it works" tab reads its saved outputs (never re-runs it)
SUPERVISED_NOTEBOOK = ROOT / "Supervised Model" / "supervised_model_for_stock_performance_v2.ipynb"
# the unsupervised notebook as executed locally (scripts/run_unsupervised_notebook.py): the run that produced
# the clusters the app uses, so its metrics match the app (the teammate's Colab run differs on 2 companies)
UNSUPERVISED_NOTEBOOK = SHARED / "notebook_run" / "ML_FinalProject_Unsupervised_v2_executed.ipynb"

FILINGS_RAW = DATA / "filings" / "raw"       # full filing text (used by the going-concern scan)
SECTIONS = DATA / "filings" / "sections"     # one JSON per filing with the extracted sections
INDEX_DIR = DATA / "index"                   # Chroma persistent store
CACHE = DATA / "cache"                       # memo cache, audit log
EVAL = ROOT / "eval"

# ---------------------------------------------------------------- SEC
def sec_identity() -> str:
    """Name + email sent with every SEC request (required by the SEC). Set it in .env."""
    ident = os.getenv("SEC_IDENTITY", "").strip()
    if not ident or "your.email" in ident:
        raise RuntimeError("Set SEC_IDENTITY in .env (copy .env.example): 'Your Name you@example.edu'")
    return ident

# Bankruptcy test cases: only filings filed before the Chapter 11 date are used.
# Same dates as TEST_CASES in the unsupervised notebook.
TEST_CASES = {
    "WOLF": {"filed_before": "2025-06-30", "manual_cik": None},
    "LAZR": {"filed_before": "2025-12-01", "manual_cik": 1758057},
}

# ---------------------------------------------------------------- RAG
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# bge models retrieve better when the query (not the passage) carries this instruction
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Comparison model for the retrieval evaluation only (paid API, 50M free tokens per account,
# $0.12 per million after that; 32k-token context, 1024 dimensions). The app uses EMBEDDING_MODEL.
VOYAGE_MODEL = "voyage-finance-2"
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")

CHROMA_COLLECTION = "filings"
INDEX_VERSION = "index_2026Q4"

# bge-small reads at most 512 tokens (its own tokenizer); anything longer is silently cut off,
# so every chunk must stay under that, counted with the embedding model's tokenizer.
EMBED_MAX_TOKENS = 512
CHUNK_TOKENS = 450          # target size for MD&A chunks (experiment: 250 vs. 450)
CHUNK_OVERLAP = 75
MAX_RISK_FACTOR_TOKENS = 480  # a risk factor longer than this is split again
TOP_K = 5
# Freshness: when a search does not ask for a form, keep at least this many 10-Q passages in the top k
# (dense / BM25 ignore dates, so the 10-K's older figure could crowd out the 10-Q's newer one).
# Chosen on the retrieval test set (eval/retrieval_questions.json, process log §12.2). 0 = off.
MIN_10Q_PASSAGES = 1
# "Search small, read big": search the chunks, but give the LLM the whole risk factor / MD&A sub-section
# ("parent") each hit belongs to, so a figure comes with its explanation. A parent longer than this is cut
# to a window of whole chunks around the hit. 1,200 keeps ~94% of parents whole (450-token index).
EXPAND_TO_PARENT = True
PARENT_MAX_TOKENS = 1200
# Top cosine similarity below this -> "needs analyst review". PROVISIONAL (Phase 2 test): on-topic questions
# scored >= 0.735, nonsense questions <= 0.52. Re-calibrate on the eval set's unanswerable questions (Phase 6).
LOW_CONFIDENCE_SCORE = 0.62
GOING_CONCERN_MIN_SCORE = None  # semantic going-concern passages kept only above this (scan decides found/not)

GOING_CONCERN_PHRASES = [
    "substantial doubt",
    "ability to continue as a going concern",
    "continue as a going concern",
]

# ---------------------------------------------------------------- LLM / agent
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL = "claude-opus-5-5"   # one place to switch models (team decision)
MAX_TOOL_CALLS = 6              # per chat question
# Memo writer (Phase 4). Effort = how much the model reasons (low | medium | high | xhigh | max);
# Opus 5.5 defaults to medium, so it is set explicitly.
MEMO_EFFORT = "high"
MEMO_MAX_TOKENS = 16000
# Server-side fallback if the model declines a request (beta); the API picks the fallback model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# USD per million tokens (input, output), for the cost estimate in the memo record. Check current pricing.
# (input, output, cache write, cache read); cache write = 1.25x input, cache read = 0.05x input on Opus 5.5
LLM_PRICES = {"claude-opus-5-5": (4.00, 20.00, 5.00, 0.20)}

# Agent chat (Phase 5)
CHAT_EFFORT = "medium"          # chat should feel responsive; the memo uses "high"
CHAT_MAX_TOKENS = 8000          # per model response
MAX_LLM_CALLS = 8               # per question: hard stop on loop iterations (MAX_TOOL_CALLS above caps tools)
QUESTION_TIMEOUT_S = 180        # per question, wall clock
QUESTION_TOKEN_CAP = 200_000    # per question, input + output tokens summed over all calls
AUDIT_LOG = CACHE / "audit" / "audit_log.jsonl"
