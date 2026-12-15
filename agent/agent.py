"""Agent chat (plan §4.7): follow-up questions about one company, answered with a tool-use loop.

Our own loop (not the SDK's tool runner), because we need to log every step for the trace / audit log and to
enforce limits between steps. One question:

  1. The question is added to the conversation. The first message already holds the company context
     (screen facts, checklist passages, memo), cached so later calls reuse it cheaply.
  2. Claude answers or asks for tools (get_ratios, get_peer_group, compare_companies, get_model_signal,
     search_filings). We run them via tools.call_tool, format the results the same way as the memo
     (numbers pre-formatted, passages wrapped as data) and send them back. Repeat.
  3. Limits: at most MAX_TOOL_CALLS tool calls, MAX_LLM_CALLS model calls, QUESTION_TIMEOUT_S seconds and
     QUESTION_TOKEN_CAP tokens per question. When one is hit, the next call has tools switched off
     (tool_choice "none"), so the model must answer with what it has.
  4. The final answer is JSON: answer_type + sentences with citations. The same code check as the memo keeps
     a sentence only if its citations are IDs seen in this session; numbers are checked; advice-like
     wording is flagged.
  5. Trace (each step) is returned for the "How it works" tab, and the turn is written to the audit log.

Usage:
    from agent.agent import ChatSession
    chat = ChatSession("INTC")
    res = chat.ask("Why did Intel's operating margin turn negative?")
    print(res["markdown"])
    .venv-rag/bin/python -m agent.agent INTC "Compare Intel's debt/equity with MU and TXN"
    .venv-rag/bin/python -m agent.agent INTC          # interactive
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from agent import tools  # noqa: E402
from agent.audit import log_event  # noqa: E402
from agent.memo import (MemoError, _norm_num, allowed_ids, build_context, bundle_passages,  # noqa: E402
                        check_sentences, estimate_cost, fmt, passage_context, signal_view, write_memo)
from agent.prompts import AGENT_PROMPT_VERSION, AGENT_SYSTEM  # noqa: E402
from agent.workflow import injection_message, run_screen  # noqa: E402

ANSWER_TYPES = ["answer", "not_covered", "refusal", "clarification"]
TOOL_CITE = {"get_ratios": "T:ratios", "get_peer_group": "T:peers", "get_model_signal": "T:signal",
             "compare_companies": "T:compare_companies"}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_type": {"type": "string", "enum": ANSWER_TYPES},
        "sentences": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "citations"], "additionalProperties": False}},
    },
    "required": ["answer_type", "sentences"], "additionalProperties": False,
}
# Advice-like wording in an answer (flagged for review, on top of the prompt rule)
ADVICE_RE = re.compile(r"\b(?:i|we) (?:would )?(?:recommend|suggest|advise) (?:buying|selling|holding|investors)|"
                       r"\bprice target (?:of|is)\b|\b(?:strong )?(?:buy|sell|hold) (?:rating|recommendation)\b|"
                       r"\byou should (?:buy|sell|hold|invest)|\bgood (?:time|moment) to (?:buy|sell)\b|"
                       r"\b(?:undervalued|overvalued)\b", re.I)
# ...but not in a sentence that declines ("I can't give ... a buy recommendation")
DECLINE_RE = re.compile(r"\b(?:can't|cannot|can not|won't|will not|unable to|not able to|don't|do not)\s+"
                        r"(?:give|provide|offer|make|set|share|issue)\b", re.I)
NO_ANSWER = ("I could not produce an answer supported by the sources for this question. "
             "Try rephrasing it, or check the filings directly.")


class ChatSession:
    """One analyst, one company, many questions."""

    def __init__(self, ticker: str, user: str = "analyst", use_memo: bool = True):
        import anthropic

        self.client = anthropic.Anthropic()
        self.user = user
        self.bundle = run_screen(ticker)                 # raises tools.ToolInputError for unknown tickers
        self.ticker = self.bundle["ticker"]
        self.memo = None
        if use_memo:
            try:
                self.memo = write_memo(self.ticker, user=user)
            except MemoError as e:                       # chat still works without the memo
                self.memo_error = str(e)
        ctx, self.numbers = build_context(self.bundle)
        ctx = ctx.rsplit("\n\nWrite the memo for", 1)[0]
        if self.memo:
            ctx += f"\n\n<memo>\n{self.memo['markdown']}\n</memo>"
        self.context = f"<company_context>\n{ctx}\n</company_context>"
        self.allowed = allowed_ids(self.bundle)
        self.passage_text = bundle_passages(self.bundle)
        self.messages: list = []
        self.turns = 0
        log_event("chat_start", user=user, ticker=self.ticker, memo_hash=self.memo and self.memo["cache_key"],
                  versions={**self.bundle["versions"], "prompt": AGENT_PROMPT_VERSION, "llm": config.LLM_MODEL})

    # ------------------------------------------------------------ tool results, formatted for the model
    def _keep(self, s):
        if s is not None:
            self.numbers.add(_norm_num(s))
        return s

    def _llm_view(self, name: str, res: dict) -> str:
        """What the model sees from a tool: numbers pre-formatted, passages wrapped as data.
        Also registers the citable IDs, numbers and passage texts for the answer check."""
        if "error" in res:
            # an error message is still a tool result the answer may cite ("X is not in the universe")
            if name in TOOL_CITE:
                self.allowed.add(TOOL_CITE[name])
                return json.dumps({"citation": TOOL_CITE[name], **res})
            return json.dumps(res)
        k = self._keep
        if name == "get_ratios":
            self.allowed.add("T:ratios")
            metrics = {}
            for key, m in res["metrics"].items():
                if m["not_meaningful"]:
                    metrics[key] = {"name": m["name"], "not_meaningful": True}
                    continue
                metrics[key] = {"name": m["name"], "value": k(fmt(m["value"], m["unit"])),
                                "cluster_median": k(fmt(m["cluster_median"], m["unit"])),
                                "nearest_peers_median": k(fmt(m["nearest_peers_median"], m["unit"])),
                                "percentile_in_cluster": m["cluster_percentile"], "assessment": m["assessment"],
                                "history": {fy: k(fmt(v, m["unit"])) for fy, v in m["history"].items()}}
            view = {"citation": "T:ratios", "ticker": res["ticker"], "name": res["name"],
                    "fiscal_year": res["fiscal_year"], "data_as_of": res["data_as_of"],
                    "revenue": k(fmt(res["revenue_usd"], "usd")), "peer_group": res["peer_group"],
                    "metrics": metrics, "data_notes": res["data_notes"]}
        elif name == "get_peer_group":
            self.allowed.add("T:peers")
            view = {"citation": "T:peers", **{x: res[x] for x in (
                "ticker", "name", "cluster_label", "cluster_size", "nearest_peers", "cluster_stability",
                "caveats", "data_as_of")},
                    "cluster_profile": [f"{x['direction']} {x['name']}" for x in res["cluster_profile"]]}
        elif name == "compare_companies":
            self.allowed.add("T:compare_companies")
            view = {"citation": "T:compare_companies", "metric": res["metric_name"],
                    "higher_is_better": res["higher_is_better"], "ranking_latest": res["ranking_latest"],
                    "not_in_universe": res["not_in_universe"], "note": res["note"],
                    "companies": [{"ticker": c["ticker"], "name": c["name"], "not_meaningful": c["not_meaningful"],
                                   "values": {f"FY{v['fiscal_year']} (ends {v['fiscal_year_end']})":
                                              k(fmt(v["value"], res["unit"])) for v in c["values"]}}
                                  for c in res["companies"]]}
        elif name == "get_model_signal":
            self.allowed.add("T:signal")
            view = signal_view(res, k)
        elif name == "search_filings":
            parts = [f'<search query="{html.escape(res["query"])}" top_score="{res["top_score"]}" '
                     f'low_confidence="{str(res["low_confidence"]).lower()}">']
            shown = set()
            for p in res["passages"]:
                pid = f"P:{p['chunk_id']}"
                key = p.get("parent_id") or p["chunk_id"]
                if key in shown:                 # same section already shown in this result: don't repeat it
                    continue
                shown.add(key)
                self.allowed.add(pid)
                self.passage_text[pid] = passage_context(p)
                if p.get("injection_signals"):
                    msg = injection_message(p)
                    if msg not in self._injection:
                        self._injection.append(msg)
                parts.append(f'<passage id="{pid}" form="{p["form_type"]}" period="{p["fiscal_period"]} '
                             f'{p["fiscal_year"]}" period_end="{p.get("period_end", "")}" '
                             f'filed="{p.get("filed_date", "")}" '
                             f'heading="{html.escape((p.get("subheading") or "")[:150])}" '
                             f'score="{p["score"]}">\n{html.escape(passage_context(p))}\n</passage>')
            parts.append("</search>")
            return "\n".join(parts)
        else:
            view = res
        return json.dumps(view, ensure_ascii=False)

    @staticmethod
    def _summary(name: str, args: dict, res: dict) -> str:
        """One line for the trace."""
        if "error" in res:
            return f"error: {res['error'][:120]}"
        if name == "search_filings":
            ids = ", ".join(p["chunk_id"] for p in res["passages"][:3])
            return f"top score {res['top_score']}{' (low confidence)' if res['low_confidence'] else ''}: {ids}"
        if name == "get_ratios":
            return f"{res['ticker']} ratios FY{res['fiscal_year']} vs. '{res['peer_group']['cluster_label']}'"
        if name == "get_peer_group":
            return f"{res['ticker']} in '{res['cluster_label']}', nearest: " + \
                ", ".join(p["ticker"] for p in res["nearest_peers"])
        if name == "compare_companies":
            return f"{res['metric_name']}: ranking {', '.join(res['ranking_latest'])}"
        if name == "get_model_signal":
            if res.get("is_placeholder"):
                return "placeholder score"
            return f"{res['ticker']}: {res.get('signal_class')}" if res.get("available") else "not scored"
        return "ok"

    # ------------------------------------------------------------ the loop
    def ask(self, question: str) -> dict:
        import anthropic

        question = str(question or "").strip()
        t0 = time.perf_counter()
        self.turns += 1
        self._n_before = len(self.messages)
        self._injection: list[str] = []          # warnings for passages this question's searches returned
        content = [{"type": "text", "text": question}]
        if not self.messages:      # first question carries the company context (cached prefix)
            content.insert(0, {"type": "text", "text": self.context, "cache_control": {"type": "ephemeral"}})
        self.messages.append({"role": "user", "content": content})

        trace, n_tools, n_llm, tokens, cost = [], 0, 0, 0, 0.0
        stop, forced, final, error = "complete", False, None, None
        while True:
            if not forced:
                if n_llm >= config.MAX_LLM_CALLS - 1:
                    stop, forced = "llm_call_limit", True
                elif time.perf_counter() - t0 > config.QUESTION_TIMEOUT_S:
                    stop, forced = "timeout", True
                elif tokens > config.QUESTION_TOKEN_CAP:
                    stop, forced = "token_cap", True
            t_call = time.perf_counter()
            try:
                resp = self.client.beta.messages.create(
                    model=config.LLM_MODEL, max_tokens=config.CHAT_MAX_TOKENS,
                    betas=[config.FALLBACK_BETA], fallbacks="default",
                    system=AGENT_SYSTEM, tools=tools.TOOL_SCHEMAS,
                    tool_choice={"type": "none"} if forced else {"type": "auto"},
                    output_config={"effort": config.CHAT_EFFORT,
                                   "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
                    messages=self.messages,
                )
            except anthropic.APIStatusError as e:
                error = f"Anthropic API error {e.status_code}: {e.message}"
                break
            except anthropic.APIConnectionError:
                error = "Could not reach the Anthropic API (network)."
                break
            n_llm += 1
            u = resp.usage
            tokens += u.input_tokens + u.output_tokens + (u.cache_read_input_tokens or 0) + \
                (u.cache_creation_input_tokens or 0)
            cost += estimate_cost(resp.model, u) or 0
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            trace.append({"step": len(trace) + 1, "type": "llm", "model": resp.model,
                          "stop_reason": resp.stop_reason, "tool_requests": [t.name for t in tool_uses],
                          "input_tokens": u.input_tokens, "cache_read_tokens": u.cache_read_input_tokens or 0,
                          "output_tokens": u.output_tokens, "seconds": round(time.perf_counter() - t_call, 1)})
            if resp.stop_reason == "refusal":
                error = "The model declined to answer this question."
                break
            if resp.stop_reason == "max_tokens":
                error = "The answer was cut off (max_tokens)."
                break
            self.messages.append({"role": "assistant", "content": resp.content})
            if not tool_uses:
                final = next((b.text for b in resp.content if b.type == "text"), None)
                break

            results, limit_hit = [], False
            for tu in tool_uses:
                if n_tools >= config.MAX_TOOL_CALLS:
                    limit_hit = True
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                                    "content": "Tool-call limit reached for this question. Answer now with the "
                                               "information you already have, and say what is missing."})
                    trace.append({"step": len(trace) + 1, "type": "tool", "tool": tu.name, "input": tu.input,
                                  "summary": "not run: tool-call limit reached", "seconds": 0})
                    continue
                n_tools += 1
                t_tool = time.perf_counter()
                res = tools.call_tool(tu.name, tu.input)
                results.append({"type": "tool_result", "tool_use_id": tu.id,
                                "content": self._llm_view(tu.name, res), "is_error": "error" in res})
                trace.append({"step": len(trace) + 1, "type": "tool", "tool": tu.name, "input": tu.input,
                              "summary": self._summary(tu.name, tu.input, res),
                              "seconds": round(time.perf_counter() - t_tool, 2)})
            self.messages.append({"role": "user", "content": results})
            if limit_hit and not forced:
                stop, forced = "tool_call_limit", True

        return self._finish(question, final, error, stop, trace, n_tools, n_llm, tokens, cost, t0)

    def _finish(self, question, final, error, stop, trace, n_tools, n_llm, tokens, cost, t0) -> dict:
        answer_type, kept, dropped, unverified = "error", [], [], []
        if final is not None:
            try:
                raw = json.loads(final)
                answer_type = raw.get("answer_type", "answer")
                kept, dropped, unverified = check_sentences(
                    raw.get("sentences", []), "answer", self.allowed, self.passage_text, self.numbers,
                    uncited_ok=answer_type in ("clarification", "refusal", "not_covered"))
            except json.JSONDecodeError:
                error = "The model did not return valid JSON."
        if error:
            # a failed question is removed from the conversation, so the next question starts clean
            del self.messages[self._n_before:]
        advice = [s["text"] for s in kept if ADVICE_RE.search(s["text"]) and not DECLINE_RE.search(s["text"])]

        lines = [f"- {s['text']} " + " ".join(f"[{c}]" for c in s["citations"]) for s in kept]
        if not lines:
            lines = [f"*{error or NO_ANSWER}*"]
        if stop != "complete":
            lines.append(f"\n*Stopped early ({stop.replace('_', ' ')}); the answer may be incomplete.*")
        res = {"ticker": self.ticker, "turn": self.turns, "question": question, "answer_type": answer_type,
               "sentences": kept, "dropped": dropped, "unverified_numbers": unverified, "advice_flags": advice,
               "markdown": "\n".join(lines).strip(), "injection_flags": list(getattr(self, "_injection", [])), "stop": stop, "error": error, "trace": trace,
               "tool_calls": n_tools, "llm_calls": n_llm, "tokens": tokens, "cost_usd_estimate": round(cost, 4),
               "seconds": round(time.perf_counter() - t0, 1)}
        log_event("chat_turn", user=self.user, ticker=self.ticker, turn=self.turns, question=question,
                  answer_type=answer_type, refusal=answer_type == "refusal", answer=[s["text"] for s in kept],
                  citations=sorted({c for s in kept for c in s["citations"]}),
                  tool_calls=[{"tool": t["tool"], "input": t["input"], "summary": t["summary"]}
                              for t in trace if t["type"] == "tool"],
                  dropped=len(dropped), unverified_numbers=len(unverified), advice_flags=advice,
                  injection_flags=res["injection_flags"], stop=stop,
                  error=error, memo_hash=self.memo and self.memo["cache_key"],
                  as_of={"ratios": self.bundle["as_of"]["ratios"],
                         "filings": [f"{f['form_type']} {f['period_end']}" for f in self.bundle["as_of"]["filings"]]},
                  versions={**self.bundle["versions"], "prompt": AGENT_PROMPT_VERSION, "llm": config.LLM_MODEL},
                  tokens=tokens, cost_usd_estimate=res["cost_usd_estimate"], seconds=res["seconds"])
        return res


def print_result(r: dict) -> None:
    print(f"\n[{r['answer_type']}] {r['markdown']}")
    print(f"  ({r['tool_calls']} tool calls, {r['llm_calls']} model calls, {r['tokens']:,} tokens, "
          f"~${r['cost_usd_estimate']}, {r['seconds']}s, stop: {r['stop']})")
    for t in r["trace"]:
        if t["type"] == "tool":
            print(f"   step {t['step']}: {t['tool']}({json.dumps(t['input'])[:90]}) -> {t['summary'][:110]}")
    for d in r["dropped"]:
        print(f"   dropped ({d['reason']}): {d['text'][:100]}")
    for u in r["unverified_numbers"]:
        print(f"   unverified number {u['number']}: {u['text'][:100]}")
    for a in r["advice_flags"]:
        print(f"   ADVICE-LIKE WORDING: {a[:100]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python -m agent.agent TICKER ["question"]')
    try:
        chat = ChatSession(sys.argv[1])
    except tools.ToolInputError as e:
        sys.exit(str(e))
    if len(sys.argv) > 2:
        print_result(chat.ask(" ".join(sys.argv[2:])))
    else:
        print(f"Chat about {chat.ticker}. Empty line to quit.")
        while (q := input("\n> ").strip()):
            print_result(chat.ask(q))
