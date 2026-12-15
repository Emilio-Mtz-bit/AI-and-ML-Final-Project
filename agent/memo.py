"""Memo writer (plan §4.6): one LLM call turns the run_screen bundle into a cited analyst memo.

Pipeline
  1. run_screen(ticker)                -> bundle (Phase 3, no LLM)
  2. build_context(bundle)             -> compact facts with pre-formatted numbers + passages wrapped as data
  3. one Claude call (structured JSON) -> sections of {"text", "citations"} sentences
  4. check_memo(raw, bundle)           -> keeps a sentence only if every citation is a real ID from this
                                          bundle; reports numbers it could not match and coverage gaps
  5. render_markdown(...)              -> memo with data dates, citations and the disclaimer (added by code)
  6. cache                             -> data/cache/memos/, keyed by ticker + latest filing period +
                                          model / index / prompt versions (reopening costs nothing)

Usage:
    from agent.memo import write_memo
    memo = write_memo("MSFT")            # cached after the first call
    print(memo["markdown"])
    .venv-rag/bin/python -m agent.memo MSFT WOLF NVDA [--refresh] [--dry-run]
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from agent import tools  # noqa: E402
from agent.prompts import MEMO_SECTIONS, MEMO_SYSTEM, PROMPT_VERSION  # noqa: E402
from agent.workflow import run_screen  # noqa: E402
from agent.audit import log_event  # noqa: E402
from contracts import CITATION_RE, task  # noqa: E402

MEMOS = config.CACHE / "memos"
TOOL_IDS = {"ratios": "T:ratios", "peers": "T:peers", "signal": "T:signal", "checklist": "T:checklist",
            "filings": "T:filings"}
UNCITED_OK = {"open_questions"}       # questions are not claims; every other sentence needs a citation
DISCLAIMER = ("This memo is generated automatically from public SEC filings and financial ratios for analysis "
              "only. It is not investment advice and does not recommend buying, selling or holding any security. "
              "Verify cited passages before relying on them.")
NUM_RE = re.compile(r"[-−]?\$?\d[\d,]*(?:\.\d+)?\s?(?:%|x\b|B\b)")


PASSAGE_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _is_minor(v: str) -> bool:
    """Years and small whole numbers ("12 months", "Q3") are not checked against passages."""
    if "." in v:
        return False
    n = int(v.lstrip("-") or 0)
    return n < 100 or 1990 <= n <= 2035


class MemoError(RuntimeError):
    pass


# ---------------------------------------------------------------- number formatting (shared with the check)
def fmt(value, unit: str) -> str | None:
    if value is None:
        return None
    if unit == "pct":
        return f"{value * 100:.1f}%"
    if unit == "x":
        return f"{value:.1f}x" if abs(value) >= 10 else f"{value:.2f}x"
    if unit == "usd":
        return f"${value / 1e9:.1f}B"
    return str(value)


def _norm_num(s: str) -> str:
    return s.replace("−", "-").replace(",", "").replace(" ", "").lstrip("+")


def signal_view(d: dict, keep=lambda s: s) -> dict:
    """What the LLM sees from the supervised model's output (memo and agent). Wording comes from the task
    (contracts.TASKS) so the same code works whatever the model predicts; keep() registers numbers."""
    t = task(d.get("task"))
    if d.get("is_placeholder") or not d.get("available"):
        return {"citation": "T:signal", "ticker": d.get("ticker"), "signal_name": t["name"],
                "is_placeholder": bool(d.get("is_placeholder")), "available": bool(d.get("available")),
                "message": d.get("message")}
    effect = {"up": t["driver_up"], "down": t["driver_down"]}
    for n in NUM_RE.findall(f"{d.get('model_evidence') or ''} {d.get('class_rule') or ''}"):  # "95% interval", "<= 10%"
        keep(n)
    return {
        "citation": "T:signal", "ticker": d["ticker"], "is_placeholder": False, "available": True,
        "signal_name": t["name"], "model_question": t["question"], "how_to_report": t["llm_rule"],
        "probability": keep(fmt(d["probability"], "pct")), "probability_means": t["prob_label"],
        "signal_class": d["signal_class"], "class_rule": d.get("class_rule"),
        "score_percentile": None if d.get("score_pctile") is None else int(d["score_pctile"]),
        "top_drivers": [{"feature": x.get("label", x["feature"]), "story": x.get("story"),
                         "value": keep(x.get("value")) if isinstance(x.get("value"), str) else x.get("value"),
                         "percentile_vs_peers": x.get("peer_percentile"), "effect": effect[x["effect"]]}
                        for x in d["top_drivers"]],
        "reliability": d["reliability"], "reliability_reason": d["reliability_reason"],
        "scored_filing": {"filing_date": d["data_as_of"], "quarter_end": d.get("period_end")},
        "model_evidence": d.get("model_evidence"),
    }


# ---------------------------------------------------------------- 2. context for the LLM
def build_context(b: dict) -> tuple[str, set[str]]:
    """Returns the user message and the set of formatted numbers it contains (for the numbers check)."""
    r, p, d, c = b["ratios"], b["peers"], b["signal"], b["checklist"]
    numbers: set[str] = set()

    def keep(s):
        if s is not None:
            numbers.add(_norm_num(s))
        return s

    metrics = {}
    for key, m in r.get("metrics", {}).items():
        if m["not_meaningful"]:
            metrics[key] = {"name": m["name"], "not_meaningful": True}
            continue
        metrics[key] = {
            "name": m["name"], "value": keep(fmt(m["value"], m["unit"])),
            "cluster_median": keep(fmt(m["cluster_median"], m["unit"])),
            "nearest_peers_median": keep(fmt(m["nearest_peers_median"], m["unit"])),
            "percentile_in_cluster": m["cluster_percentile"], "assessment": m["assessment"],
            "history": {fy: keep(fmt(v, m["unit"])) for fy, v in m["history"].items()},
        }
    signal = signal_view(d, keep)

    checklist = {}
    for item in ("main_risks", "liquidity_debt", "going_concern", "outlook"):
        sec = c.get(item, {})
        checklist[item] = {"passage_ids": [f"P:{x['chunk_id']}" for x in sec.get("passages", [])],
                           "low_confidence": sec.get("low_confidence")}
        if item == "going_concern":
            checklist[item].update(found=sec.get("found"), status=sec.get("status"))
        else:
            checklist[item]["sources"] = sec.get("sources")

    screen = {
        "company": b["company"],
        "test_case_rule": (f"only data and filings published before {config.TEST_CASES[b['ticker']]['filed_before']}"
                           if b["ticker"] in config.TEST_CASES else None),
        "T:filings": {"ratios_fiscal_year_end": b["as_of"]["ratios"],
                      "filings": [{k: f[k] for k in ("form_type", "fiscal_year", "fiscal_period", "period_end",
                                                      "filed_date")} for f in b["as_of"]["filings"]]},
        "T:ratios": {"fiscal_year": r.get("fiscal_year"), "revenue": keep(fmt(r.get("revenue_usd"), "usd")),
                     "metrics": metrics, "data_notes": r.get("data_notes", [])},
        "T:peers": {"cluster_label": p.get("cluster_label"), "cluster_size": p.get("cluster_size"),
                    "cluster_profile": [f"{x['direction']} {x['name']}" for x in p.get("cluster_profile", [])],
                    "nearest_peers": [f"{x['name']} ({x['ticker']})" for x in p.get("nearest_peers", [])],
                    "caveats": p.get("caveats", [])},
        "T:signal": signal,
        "T:checklist": checklist,
        "flags": [{"level": f["level"], "message": f["message"]} for f in b["flags"]],
    }

    # One block per parent section ("search small, read big"): the model reads the whole risk factor /
    # MD&A sub-section (x["context"]); two hits in the same section are shown once, with both items.
    blocks: dict[str, dict] = {}
    for item in ("main_risks", "liquidity_debt", "going_concern", "outlook"):
        for x in c.get(item, {}).get("passages", []):
            key = x.get("parent_id") or x["chunk_id"]
            if key in blocks:
                if item not in blocks[key]["items"]:
                    blocks[key]["items"].append(item)
                continue
            blocks[key] = {"x": x, "items": [item]}
    passages = []
    for blk in blocks.values():
        x = blk["x"]
        attrs = (f'id="P:{x["chunk_id"]}" checklist_item="{",".join(blk["items"])}" form="{x["form_type"]}" '
                 f'period="{x["fiscal_period"]} {x["fiscal_year"]}" period_end="{x.get("period_end", "")}" '
                 f'filed="{x.get("filed_date", "")}" '
                 f'section="{html.escape(x.get("section_name", ""))}" '
                 f'heading="{html.escape((x.get("subheading") or "")[:150])}"')
        passages.append(f"<passage {attrs}>\n{html.escape(passage_context(x))}\n</passage>")

    msg = (f"<screen>\n{json.dumps(screen, indent=1, ensure_ascii=False)}\n</screen>\n\n"
           f"<filing_passages>\n" + "\n\n".join(passages) + "\n</filing_passages>\n\n"
           f"Write the memo for {b['company']['name']} ({b['ticker']}).")
    return msg, numbers


def output_schema() -> dict:
    sentence = {"type": "object", "properties": {"text": {"type": "string"},
                                                 "citations": {"type": "array", "items": {"type": "string"}}},
                "required": ["text", "citations"], "additionalProperties": False}
    props = {key: {"type": "array", "items": sentence} for key, _ in MEMO_SECTIONS}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


# ---------------------------------------------------------------- 3. the LLM call
def call_llm(user_msg: str) -> tuple[dict, dict]:
    import anthropic  # imported here so the offline parts work without the SDK configured

    client = anthropic.Anthropic()
    t0 = time.perf_counter()
    try:
        with client.beta.messages.stream(
            model=config.LLM_MODEL,
            max_tokens=config.MEMO_MAX_TOKENS,
            betas=[config.FALLBACK_BETA],
            fallbacks="default",
            system=MEMO_SYSTEM,
            output_config={"effort": config.MEMO_EFFORT,
                           "format": {"type": "json_schema", "schema": output_schema()}},
            messages=[{"role": "user", "content": user_msg}],
        ) as stream:
            resp = stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise MemoError("The Anthropic API key was rejected; check ANTHROPIC_API_KEY in .env.") from e
    except anthropic.RateLimitError as e:
        raise MemoError("Rate limited by the Anthropic API after retries; try again later.") from e
    except anthropic.APIStatusError as e:
        raise MemoError(f"Anthropic API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise MemoError("Could not reach the Anthropic API (network).") from e

    if resp.stop_reason == "refusal":
        raise MemoError(f"The model declined to write the memo ({getattr(resp.stop_details, 'category', None)}).")
    if resp.stop_reason == "max_tokens":
        raise MemoError("The memo was cut off at max_tokens.")
    text = next((blk.text for blk in resp.content if blk.type == "text"), "")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise MemoError("The model did not return valid JSON.") from e

    u = resp.usage
    cost = estimate_cost(resp.model, u)
    meta = {"model": resp.model, "request_id": getattr(resp, "_request_id", None),
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd_estimate": cost, "seconds": round(time.perf_counter() - t0, 1),
            "fell_back": resp.model != config.LLM_MODEL}
    return raw, meta


def estimate_cost(model: str, usage) -> float | None:
    """USD estimate from the response's token usage (prices in config.LLM_PRICES)."""
    prices = config.LLM_PRICES.get(model)
    if not prices:
        return None
    p_in, p_out, p_write, p_read = prices
    write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    return round((usage.input_tokens * p_in + usage.output_tokens * p_out + write * p_write + read * p_read) / 1e6, 4)


# ---------------------------------------------------------------- 4. the checks (no LLM)
def allowed_ids(b: dict) -> set[str]:
    ids = {f"P:{cid}" for cid in b["evidence"]["passages"]}
    ids |= {TOOL_IDS[t] for t in b["evidence"]["tools"] if t in TOOL_IDS}
    return ids


def check_sentences(items: list, section: str, allowed: set[str], passage_text: dict[str, str],
                    numbers: set[str], uncited_ok: bool = False) -> tuple[list, list, list]:
    """The sentence-level check shared by the memo and the agent chat.
    Drops a sentence with an unknown citation, or with none (unless uncited_ok); reports numbers that do not
    appear in what the sentence cites. Returns (kept, dropped, unverified)."""
    tool_digits = {re.sub(r"[^\d.]", "", n) for n in numbers}
    no_sign = {v.lstrip("-") for v in numbers}
    kept, dropped, unverified = [], [], []
    for s in items or []:
        text = str(s.get("text", "")).strip()
        cites = [str(x).strip().strip("[]") for x in s.get("citations", []) if str(x).strip()]
        # citations written inside the text are moved to the list
        cites += [f"{m['kind']}:{m['ref']}" for m in CITATION_RE.finditer(text)]
        text = re.sub(r"\s+([.,;:])", r"\1", CITATION_RE.sub("", text)).strip()
        cites = list(dict.fromkeys(cites))
        if not text:
            continue
        bad = [x for x in cites if x not in allowed]
        if bad:
            dropped.append({"section": section, "text": text, "reason": f"unknown citation(s): {', '.join(bad)}"})
            continue
        if not cites and not uncited_ok:
            dropped.append({"section": section, "text": text, "reason": "no citation"})
            continue
        # numbers check (reported, not dropped): a number must appear in what the sentence cites
        if any(x.startswith("P:") for x in cites):
            source = " ".join(passage_text.get(x, "") for x in cites).replace(",", "")
            for n in PASSAGE_NUM_RE.findall(text):
                v = n.replace(",", "")
                if _is_minor(v) or v in source or v.lstrip("-") in tool_digits:
                    continue
                unverified.append({"section": section, "number": n, "text": text})
        elif cites:
            for n in NUM_RE.findall(text):
                if _norm_num(n) not in numbers and _norm_num(n).lstrip("-") not in no_sign:
                    unverified.append({"section": section, "number": n, "text": text})
        kept.append({"text": text, "citations": cites})
    return kept, dropped, unverified


def passage_context(x: dict) -> str:
    """What the model reads for a passage: its parent section if the retriever added one, else the chunk."""
    return x.get("context") or x["text"]


def bundle_passages(b: dict) -> dict[str, str]:
    """Citation ID -> the text the model read (used by the numbers check)."""
    return {f"P:{x['chunk_id']}": passage_context(x) for item in b["checklist"].values() if isinstance(item, dict)
            for x in item.get("passages", [])}


def check_memo(raw: dict, b: dict, numbers: set[str]) -> dict:
    """Citation filter + numbers check + coverage checks. Pure code, same result every time."""
    allowed, passage_text = allowed_ids(b), bundle_passages(b)
    sections, dropped, unverified = {}, [], []
    for key, _ in MEMO_SECTIONS:
        kept, d, u = check_sentences(raw.get(key, []), key, allowed, passage_text, numbers,
                                     uncited_ok=key in UNCITED_OK)
        sections[key] = kept
        dropped += d
        unverified += u

    # coverage: what the memo must not leave out
    all_kept = [s for v in sections.values() for s in v]
    cited = {c for s in all_kept for c in s["citations"]}
    issues = []
    gc = b["checklist"].get("going_concern", {})
    if gc.get("found") and not any("_GC_" in c for c in cited):
        issues.append("Going-concern language was found but no kept sentence cites it.")
    if b["signal"].get("is_placeholder") and not any(
            "placeholder" in s["text"].lower() for s in sections["model_signal"]):
        issues.append("The model score is a placeholder but the model-signal section does not say so.")
    weak_fit = any(f["source"] == "peers" and f["level"] == "warning" for f in b["flags"])
    if weak_fit and not any(w in s["text"].lower() for s in all_kept
                            for w in ("reliab", "borderline", "nearest peer", "fits poorly", "outlier")):
        issues.append("The peer cluster fits poorly but the memo does not say so.")
    for key, title in MEMO_SECTIONS:
        if key != "open_questions" and not sections[key]:
            issues.append(f"Section '{title}' is empty after the citation check.")

    n_total = sum(len(raw.get(k, []) or []) for k, _ in MEMO_SECTIONS)
    return {"sections": sections, "dropped": dropped, "unverified_numbers": unverified,
            "coverage_issues": issues,
            "stats": {"sentences": n_total, "kept": n_total - len(dropped), "dropped": len(dropped),
                      "unverified_numbers": len(unverified)}}


# ---------------------------------------------------------------- 5. rendering
def render_markdown(b: dict, checked: dict, meta: dict) -> str:
    co = b["company"]
    filings = "; ".join(f"{f['form_type']} {f['fiscal_period']} {f['fiscal_year']} (period ending {f['period_end']}, "
                        f"filed {f['filed_date']})" for f in b["as_of"]["filings"])
    v = b["versions"]
    lines = [f"# Company health memo: {co['name']} ({b['ticker']})", "",
             f"*Ratios: fiscal year ending {b['as_of']['ratios']}. Filings: {filings}.*  ",
             f"*Peer model {v['kmeans']} · supervised model {v['signal']} · index {v['index']} · "
             f"written by {meta.get('model', '?')} on {meta.get('generated_at', '')[:10]}.*", ""]
    for key, title in MEMO_SECTIONS:
        lines.append(f"## {title}")
        sents = checked["sections"].get(key, [])
        if not sents:
            lines.append("*Nothing in this section passed the citation check.*")
        for s in sents:
            cites = " ".join(f"[{c}]" for c in s["citations"])
            lines.append(f"- {s['text']} {cites}".rstrip())
        lines.append("")
    lines += ["---", f"*{DISCLAIMER}*"]
    return "\n".join(lines)


# ---------------------------------------------------------------- 6. cache + entry point
def cache_key(b: dict) -> str:
    newest = max((f["period_end"] for f in b["as_of"]["filings"]), default="none")
    v = b["versions"]
    parts = [b["ticker"], newest, b["as_of"]["ratios"], v["kmeans"], v["signal"], v["index"],
             v["embedding_model"], PROMPT_VERSION, config.LLM_MODEL, config.MEMO_EFFORT]
    if config.EXPAND_TO_PARENT:          # passages the model reads depend on this (kept out when off: old keys stay)
        parts.append(f"parent{config.PARENT_MAX_TOKENS}")
    return f"{b['ticker']}_{hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:12]}"


def _audit(rec: dict, user: str) -> None:
    log_event("memo", user=user, ticker=rec["ticker"], memo_hash=rec["cache_key"], from_cache=rec["from_cache"],
              as_of={"ratios": rec["as_of"]["ratios"],
                     "filings": [f"{f['form_type']} {f['period_end']}" for f in rec["as_of"]["filings"]]},
              versions={**rec["versions"], "prompt": rec["prompt_version"], "llm": rec["llm"]["model"]},
              stats=rec["stats"], coverage_issues=rec["coverage_issues"],
              cost_usd_estimate=0 if rec["from_cache"] else rec["llm"]["cost_usd_estimate"])


def write_memo(ticker: str, refresh: bool = False, user: str = "analyst") -> dict:
    """Memo for one company: from the cache if this exact version exists, else one LLM call."""
    b = run_screen(ticker)
    key = cache_key(b)
    path = MEMOS / f"{key}.json"
    if path.exists() and not refresh:
        rec = json.loads(path.read_text())
        rec["from_cache"] = True
        _audit(rec, user)
        return rec

    user_msg, numbers = build_context(b)
    raw, meta = call_llm(user_msg)
    meta["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    checked = check_memo(raw, b, numbers)
    rec = {"ticker": b["ticker"], "cache_key": key, "prompt_version": PROMPT_VERSION,
           "versions": b["versions"], "as_of": b["as_of"], "llm": meta,
           "raw": raw, **checked, "markdown": render_markdown(b, checked, meta)}
    MEMOS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    (MEMOS / f"{b['ticker']}.md").write_text(rec["markdown"])
    rec["from_cache"] = False
    _audit(rec, user)
    return rec


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")] or ["MSFT"]
    for tk in args:
        try:
            if "--dry-run" in sys.argv:          # prompt size only, no API call
                msg, nums = build_context(run_screen(tk))
                print(f"{tk}: prompt ~{(len(MEMO_SYSTEM) + len(msg)) // 4:,} tokens, {len(nums)} formatted numbers")
                continue
            m = write_memo(tk, refresh="--refresh" in sys.argv)
        except (tools.ToolInputError, MemoError) as e:
            print(f"{tk}: {e}")
            continue
        st, llm = m["stats"], m["llm"]
        print(f"{tk}: {'cache' if m['from_cache'] else 'new'} | kept {st['kept']}/{st['sentences']} sentences, "
              f"dropped {st['dropped']}, unverified numbers {st['unverified_numbers']}, "
              f"coverage issues {len(m['coverage_issues'])} | {llm['input_tokens']:,} in / "
              f"{llm['output_tokens']:,} out tokens, ~${llm['cost_usd_estimate']}, {llm['seconds']}s")
        for d in m["dropped"]:
            print(f"   dropped [{d['section']}] {d['reason']}: {d['text'][:110]}")
        for u in m["unverified_numbers"]:
            print(f"   unverified number {u['number']} in [{u['section']}]: {u['text'][:110]}")
        for i in m["coverage_issues"]:
            print(f"   coverage: {i}")
