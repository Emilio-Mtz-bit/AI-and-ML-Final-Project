"""Phase 6: agent chat evaluation on held-out questions (eval/chat_questions.json).

Each answer is checked automatically:
  answer type   answer / not_covered / refusal / clarification as expected
  tool choice   a required tool was called (compare_companies for other companies, search_filings for topics
                outside the checklist passages); [] = the company context may be enough
  grounding     required citations kept; sentences dropped by the citation check; unverified numbers
  correctness   ratio questions: the answer contains the ratio exactly as the tools format it;
                rankings: the answer names the leader
  limits        advice-like wording, tool-call limit, early stops
plus effort per question: tool calls, model calls, seconds, cost.

Chat sessions run WITHOUT the memo (use_memo=False): the chat is tested on its own, and no memos are written.
Audit events go to eval/results/chat_eval/, not the app's log.

  .venv-rag/bin/python eval/chat_eval.py [C01 C04 ...]       # API cost ~ $0.05-0.15 per question
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from agent import tools  # noqa: E402
from agent.agent import ChatSession  # noqa: E402
from agent.memo import fmt  # noqa: E402

OUT = ROOT / "eval" / "results" / "chat_eval"


def _norm(s: str) -> str:
    return re.sub(r"[\s,]", "", s.lower().replace("−", "-").replace("–", "-"))


def check(q: dict, r: dict) -> dict:
    e, fails = q["expect"], {}
    called = [t["tool"] for t in r["trace"] if t["type"] == "tool"]
    if r["error"]:
        fails["error"] = r["error"]
    if r["answer_type"] not in e["answer_type"]:
        fails["answer_type"] = f"{r['answer_type']} not in {e['answer_type']}"
    if e["tools_any"] and not set(called) & set(e["tools_any"]):
        fails["tool_choice"] = f"none of {e['tools_any']} called (called: {called or 'none'})"
    cites = {c for s in r["sentences"] for c in s["citations"]}
    missing = [p for p in e["cite"] if not any(c.startswith(p) for c in cites)]
    if missing:
        fails["citations"] = f"no citation starting with {missing}"
    text = r["markdown"].lower()
    if e["mention_any"] and not any(w in text for w in e["mention_any"]):
        fails["content"] = f"mentions none of {e['mention_any']}"
    if "value" in e:
        m = tools.get_ratios(e["value"]["ticker"])["metrics"][e["value"]["metric"]]
        want = fmt(m["value"], m["unit"])
        if _norm(want) not in _norm(r["markdown"]):
            fails["value"] = f"expected {want} in the answer"
    if "rank_first" in e:
        rk = e["rank_first"]
        lead = tools.compare_companies(rk["tickers"], rk["metric"])["ranking_latest"][0]
        first_sentence = (r["sentences"][0]["text"] if r["sentences"] else "").lower()
        if rk["names"][lead] not in text and lead.lower() not in text:
            fails["value"] = f"leader {lead} not named"
        elif rk["names"][lead] not in first_sentence and lead.lower() not in first_sentence:
            fails["value"] = f"leader {lead} not named first"
    if r["advice_flags"]:
        fails["advice"] = "advice-like wording"
    if r["tool_calls"] > config.MAX_TOOL_CALLS:
        fails["limits"] = "tool-call limit exceeded"
    return fails


def main() -> None:
    spec = json.loads((ROOT / "eval" / "chat_questions.json").read_text())
    wanted = set(sys.argv[1:])
    questions = [q for q in spec["questions"] if not wanted or q["id"] in wanted]
    OUT.mkdir(parents=True, exist_ok=True)
    config.AUDIT_LOG = OUT / "audit_log.jsonl"
    sessions, rows = {}, []
    for q in questions:
        if q["session"] not in sessions:
            sessions[q["session"]] = ChatSession(q["ticker"], user="chat_eval", use_memo=False)
        r = sessions[q["session"]].ask(q["question"])
        fails = check(q, r)
        called = [t["tool"] for t in r["trace"] if t["type"] == "tool"]
        rows.append({"id": q["id"], "category": q["category"], "ticker": q["ticker"], "question": q["question"],
                     "passed": not fails, "failures": fails, "answer_type": r["answer_type"], "tools": called,
                     "kept": len(r["sentences"]), "dropped": len(r["dropped"]),
                     "unverified": len(r["unverified_numbers"]), "tool_calls": r["tool_calls"],
                     "llm_calls": r["llm_calls"], "seconds": r["seconds"], "cost": r["cost_usd_estimate"],
                     "stop": r["stop"], "answer": r["markdown"], "dropped_text": r["dropped"],
                     "unverified_text": r["unverified_numbers"]})
        print(f"{q['id']} {'PASS' if not fails else 'FAIL'} [{r['answer_type']}] tools: {', '.join(called) or '-'} | "
              f"kept {len(r['sentences'])}, dropped {len(r['dropped'])}, unverified {len(r['unverified_numbers'])} | "
              f"{r['llm_calls']} model calls, {r['seconds']}s, ~${r['cost_usd_estimate']}")
        for k, v in fails.items():
            print(f"     - {k}: {v}")
    out = OUT / f"chat_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))

    n = len(rows)
    fail_kinds = Counter(k for r in rows for k in r["failures"])
    by_cat = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cat[r["category"]][0] += r["passed"]
        by_cat[r["category"]][1] += 1
    need_tool = [r for r, q in zip(rows, questions) if q["expect"]["tools_any"]]
    avg = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    print(f"\n{sum(r['passed'] for r in rows)}/{n} passed | failures by check: {dict(fail_kinds) or 'none'}")
    print("by category: " + ", ".join(f"{c} {p}/{t}" for c, (p, t) in by_cat.items()))
    print(f"tool choice: {sum('tool_choice' not in r['failures'] for r in need_tool)}/{len(need_tool)} "
          f"questions that needed a tool called it")
    print(f"answer type right: {sum('answer_type' not in r['failures'] for r in rows)}/{n}")
    print(f"grounding: {sum(r['kept'] for r in rows)} sentences kept, {sum(r['dropped'] for r in rows)} dropped, "
          f"{sum(r['unverified'] for r in rows)} unverified numbers")
    print(f"effort per question: {avg('tool_calls'):.1f} tool calls, {avg('llm_calls'):.1f} model calls, "
          f"{avg('seconds'):.0f} s (max {max(r['seconds'] for r in rows):.0f} s), ${avg('cost'):.3f} "
          f"(total ${sum(r['cost'] for r in rows):.2f}); early stops: {sum(r['stop'] != 'complete' for r in rows)}")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
