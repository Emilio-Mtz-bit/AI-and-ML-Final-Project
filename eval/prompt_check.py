"""Before/after check of a memo prompt change on the companies whose memos had flagged sentences.

Writes new memos with the current prompt (whole sections, like the app) into
eval/results/memo_eval/prompt_<version>/, judges them with the same judge as the memo evaluation, and compares
with the judge's verdicts on the previous prompt's memos (the "parent" condition of the A/B run).
Nothing is added to judgements.json or the A/B report.

    .venv-rag/bin/python -m eval.prompt_check ORCL,INTC,TXN,HPE,AAPL
"""
from __future__ import annotations

import html
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import memo_eval as me  # noqa: E402


def main(tickers: list[str]) -> None:
    me._set_condition("parent")
    from agent import memo
    from agent.prompts import PROMPT_VERSION
    out_dir = me.OUT / f"prompt_{PROMPT_VERSION}"
    memo.MEMOS = out_dir                                    # keep these memos out of the app cache and the A/B set
    old = json.loads((me.OUT / "judgements.json").read_text())
    results, total = {}, 0.0
    for t in tickers:
        rec = memo.write_memo(t, user="prompt_check")
        cost = 0.0 if rec["from_cache"] else (rec["llm"].get("cost_usd_estimate") or 0.0)
        sents = me._passage_sentences(rec)
        src = me._sources(t)
        cited = sorted({c for s in sents for c in s["citations"] if c.startswith("P:")})
        blocks = [f'<passage id="{c}">\n{html.escape(src.get(c, "(passage not found)"))}\n</passage>' for c in cited]
        lines = [f'<sentence sid="{s["sid"]}" cites="{" ".join(s["citations"])}">{html.escape(s["text"])}</sentence>'
                 for s in sents]
        msg = (src["<screen>"] + "\n\n<passages>\n" + "\n\n".join(blocks) + "\n</passages>\n\n<sentences>\n"
               + "\n".join(lines) + "\n</sentences>\n\nJudge every sentence.")
        verdict, meta = me._call_judge(msg)
        got = {j["sid"]: j for j in verdict["judgements"]}
        rows = [{**s, **{k: got.get(s["sid"], {}).get(k) for k in ("label", "issue", "reason")}} for s in sents]
        cost += meta["cost_usd_estimate"] or 0.0
        total += cost

        before = [r for k, v in old.items() if v["ticker"] == t and v["condition"] == "parent"
                  and k.endswith(me.JUDGE_VERSION) for r in v["rows"]]
        all_sents = [s for v in rec["sections"].values() for s in v]
        results[t] = {
            "memo": rec["cache_key"], "stats": rec["stats"],
            "cites_T_filings": sum("T:filings" in s["citations"] for s in all_sents),
            "before": dict(Counter(r["label"] for r in before)), "after": dict(Counter(r["label"] for r in rows)),
            "after_flagged": [{k: r[k] for k in ("section", "text", "issue", "reason")}
                              for r in rows if r["label"] != "supported"],
            "what_to_watch": [s["text"] for s in rec["sections"].get("what_to_watch", [])],
            "cost_usd": round(cost, 3)}
        r = results[t]
        print(f"{t:5} kept {r['stats']['kept']}/{r['stats']['sentences']} | unverified {r['stats']['unverified_numbers']}"
              f" | T:filings cited {r['cites_T_filings']}x | judged before {r['before']} after {r['after']}"
              f" | ${cost:.3f}")
    path = me.OUT / f"prompt_check_{PROMPT_VERSION}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"total ${total:.2f} -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main([t.strip().upper() for t in (sys.argv[1] if len(sys.argv) > 1 else "ORCL,INTC,TXN,HPE,AAPL").split(",")])
