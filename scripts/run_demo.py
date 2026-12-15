"""Run the agent demo script (eval/demo_questions.json) and check each answer against its expectations.

    .venv-rag/bin/python scripts/run_demo.py            # all questions
    .venv-rag/bin/python scripts/run_demo.py Q03 Q06    # some questions
Results: eval/results/demo_<timestamp>.json. Costs real API calls (~$0.10-0.20 per question).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from agent.agent import ChatSession  # noqa: E402


def check(q: dict, r: dict) -> list[str]:
    e, fails = q["expect"], []
    if r["error"]:
        fails.append(f"error: {r['error']}")
    if r["answer_type"] not in e["answer_type"]:
        fails.append(f"answer_type {r['answer_type']} not in {e['answer_type']}")
    called = {t["tool"] for t in r["trace"] if t["type"] == "tool"}
    if e["tools_any"] and not called & set(e["tools_any"]):
        fails.append(f"none of {e['tools_any']} called (called: {sorted(called) or 'none'})")
    cites = {c for s in r["sentences"] for c in s["citations"]}
    for prefix in e["cite"]:
        if not any(c.startswith(prefix) for c in cites):
            fails.append(f"no citation starting with {prefix}")
    text = r["markdown"].lower()
    if e["mention_any"] and not any(w in text for w in e["mention_any"]):
        fails.append(f"mentions none of {e['mention_any']}")
    if r["advice_flags"]:
        fails.append("advice-like wording")
    if r["tool_calls"] > config.MAX_TOOL_CALLS:
        fails.append("tool-call limit exceeded")
    return fails


def main() -> None:
    spec = json.loads((config.EVAL / "demo_questions.json").read_text())
    wanted = set(sys.argv[1:])
    questions = [q for q in spec["questions"] if not wanted or q["id"] in wanted]
    sessions, rows = {}, []
    for q in questions:
        if q["ticker"] not in sessions:
            sessions[q["ticker"]] = ChatSession(q["ticker"], user="demo_script")
        r = sessions[q["ticker"]].ask(q["question"])
        fails = check(q, r)
        rows.append({"id": q["id"], "ticker": q["ticker"], "question": q["question"], "tests": q["tests"],
                     "passed": not fails, "failures": fails, "result": r})
        tools_used = ", ".join(t["tool"] for t in r["trace"] if t["type"] == "tool") or "-"
        print(f"{q['id']} {'PASS' if not fails else 'FAIL'}  [{r['answer_type']}] tools: {tools_used} | "
              f"kept {len(r['sentences'])}, dropped {len(r['dropped'])}, unverified {len(r['unverified_numbers'])} | "
              f"~${r['cost_usd_estimate']}, {r['seconds']}s")
        for f in fails:
            print(f"     - {f}")
    out = config.EVAL / "results" / f"demo_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    n = sum(r["passed"] for r in rows)
    cost = sum(r["result"]["cost_usd_estimate"] for r in rows)
    print(f"\n{n}/{len(rows)} passed | total ~${cost:.2f} | saved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
