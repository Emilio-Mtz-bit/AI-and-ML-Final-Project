"""Phase 6: retrieval evaluation on eval/retrieval_questions.json.

A retrieved chunk is a hit when its text contains one of the question's evidence phrases, so the same
questions score any index (250 / 450 tokens, bge / Voyage) even though chunk IDs differ.

    .venv-rag/bin/python eval/retrieval_eval.py --fill     # check evidence, write gold_chunk_ids (450 index)
    .venv-rag/bin/python eval/retrieval_eval.py            # Hit@1, Hit@5, MRR for dense / bm25 / hybrid
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

QUESTIONS = config.EVAL / "retrieval_questions.json"


def norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def is_hit(text: str, evidence: list[str]) -> bool:
    t = norm(text)
    return any(norm(e) in t for e in evidence)


def fill(data: dict, tokens: int) -> int:
    """Find the chunks containing each evidence phrase; report problems; write the 450-token gold IDs."""
    chunks = pd.read_parquet(config.INDEX_DIR / f"chunks_c{tokens}.parquet")
    problems = 0
    for q in data["questions"]:
        own = chunks[chunks["ticker"] == q["ticker"]]
        if not q["answerable"]:
            continue
        for e in q["evidence"]:
            if not own["text"].map(lambda t: norm(e) in norm(t)).any():
                print(f"{q['id']}: evidence not found: {e!r}"); problems += 1
        gold = own[own["text"].map(lambda t: is_hit(t, q["evidence"]))]
        forms = sorted(set(gold["form_type"]))
        if q.get("form_needed") in ("10-K", "10-Q") and q["form_needed"] not in forms:
            print(f"{q['id']}: expected in {q['form_needed']}, found in {forms}"); problems += 1
        if tokens == 450:
            q["gold_chunk_ids"] = gold["chunk_id"].tolist()
        print(f"{q['id']} {q['ticker']:5} {len(gold)} gold  {', '.join(gold['chunk_id'])}")
    return problems


def evaluate(data: dict, tokens: int, embedder: str, modes: list[str], min_10q: int | None = None) -> dict:
    from rag.retriever import Retriever
    r = Retriever(embedder, tokens)
    rows = []
    for q in data["questions"]:
        for mode in modes:
            res = r.search(q["question"], q["ticker"], k=config.TOP_K, mode=mode, min_10q=min_10q)
            ranks = [p["rank"] for p in res["passages"] if q["answerable"] and is_hit(p["text"], q["evidence"])]
            first = min(ranks) if ranks else None
            rows.append({"id": q["id"], "mode": mode, "answerable": q["answerable"],
                         "form_needed": q.get("form_needed"), "first_hit_rank": first,
                         "top_score": res.get("top_score", 0.0), "low_confidence": res["low_confidence"],
                         "top_chunk": res["passages"][0]["chunk_id"] if res["passages"] else None})
    df = pd.DataFrame(rows)
    ans = df[df["answerable"]]
    summary = ans.groupby("mode").agg(
        hit1=("first_hit_rank", lambda s: (s == 1).mean()),
        hit5=("first_hit_rank", lambda s: s.notna().mean()),
        mrr=("first_hit_rank", lambda s: s.map(lambda x: 1 / x if pd.notna(x) else 0).mean()),
        low_conf_on_answerable=("low_confidence", "mean"))
    una = df[~df["answerable"]].groupby("mode")["low_confidence"].mean().rename("low_conf_on_unanswerable")
    summary = summary.join(una).round(3)
    q10 = config.MIN_10Q_PASSAGES if min_10q is None else min_10q
    print(f"\nIndex c{tokens} / {embedder} / 10-Q quota {q10}: {ans['id'].nunique()} answerable, "
          f"{df[~df['answerable']]['id'].nunique()} unanswerable, k={config.TOP_K}")
    print(summary.to_string())
    print("\nMisses (no hit in top k):")
    print(ans[ans["first_hit_rank"].isna()][["id", "mode", "form_needed", "top_chunk", "top_score"]].to_string(index=False))
    print("\nTop scores: answerable min %.3f / unanswerable max %.3f (threshold %.2f)" % (
        ans["top_score"].min(), df[~df["answerable"]]["top_score"].max(), config.LOW_CONFIDENCE_SCORE))
    return {"summary": summary.reset_index().to_dict("records"), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", action="store_true", help="check evidence phrases and write gold_chunk_ids")
    ap.add_argument("--tokens", type=int, default=config.CHUNK_TOKENS)
    ap.add_argument("--embedder", default="bge")
    ap.add_argument("--modes", default="dense,bm25,hybrid")
    ap.add_argument("--min-10q", type=int, default=None, help="10-Q quota (default config.MIN_10Q_PASSAGES; 0 = off)")
    a = ap.parse_args()
    data = json.loads(QUESTIONS.read_text())
    if a.fill:
        n = fill(data, a.tokens)
        if a.tokens == 450:
            QUESTIONS.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
        print(f"\n{n} problem(s)")
        sys.exit(1 if n else 0)
    out = evaluate(data, a.tokens, a.embedder, a.modes.split(","), a.min_10q)
    path = config.EVAL / "results" / f"retrieval_c{a.tokens}_{a.embedder}_q{config.MIN_10Q_PASSAGES if a.min_10q is None else a.min_10q}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    print(f"\nSaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
