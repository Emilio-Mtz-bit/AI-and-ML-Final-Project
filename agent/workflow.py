"""Fixed workflow (plan §4.5): run_screen(ticker) calls every tool in the same order, with no LLM.

It returns one JSON-serialisable bundle that the dashboard shows and the memo (Phase 4) is written from:
  company, as_of dates, ratios, peers, signal (supervised model), checklist (4 filing questions),
  flags (everything the analyst should notice, in one list), evidence (every citable ID), versions.

Same input -> same output (apart from generated_at / timings), so it can be tested without an API key.

Usage:
    from agent.workflow import run_screen
    bundle = run_screen("MSFT")
    .venv-rag/bin/python -m agent.workflow MSFT            # summary in the terminal
    .venv-rag/bin/python -m agent.workflow MSFT --save     # also data/cache/screens/MSFT.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from agent import tools  # noqa: E402
from contracts import task  # noqa: E402
from rag.checklist import run_checklist  # noqa: E402

CHECKLIST_ITEMS = ("main_risks", "liquidity_debt", "going_concern", "outlook")
CHECKLIST_NAMES = {"main_risks": "Main risks", "liquidity_debt": "Liquidity and debt",
                   "going_concern": "Going concern", "outlook": "Management outlook"}
FILING_FIELDS = ("form_type", "fiscal_year", "fiscal_period", "period_end", "filed_date", "url")
SCREENS = config.CACHE / "screens"


@lru_cache(maxsize=256)
def filings_used(ticker: str) -> tuple[dict, ...]:
    """Metadata of the filings in the index for this company (newest first)."""
    out = []
    for p in config.SECTIONS.glob(f"{ticker}_*.json"):
        d = json.loads(p.read_text())
        out.append({k: d.get(k) for k in FILING_FIELDS})
    return tuple(sorted(out, key=lambda f: f["period_end"] or "", reverse=True))


def _step(fn, *args):
    """Run one tool; a failure becomes {"error": ...} so the rest of the screen still shows."""
    try:
        return fn(*args), None
    except Exception as e:  # noqa: BLE001 - the UI should degrade, not crash
        return {"error": f"{type(e).__name__}: {e}"}, f"{fn.__name__} failed: {e}"


def _flag(level: str, source: str, message: str) -> dict:
    # level: "red_flag" (serious signal), "warning" (treat result with care), "info" (context)
    return {"level": level, "source": source, "message": message}


def injection_message(p: dict) -> str:
    # No excerpt here: flags go into the LLM's prompt, and quoting the planted text would carry it (unescaped,
    # outside the <passage> data wrapper) back to the model. The passage card shows the excerpt to the analyst.
    kinds = ", ".join(dict.fromkeys(x["signal"] for x in p["injection_signals"]))
    return (f"Passage {p['chunk_id']} contains text that seems addressed to an AI ({kinds}). The AI was told "
            "to treat it as data and not follow it; open the passage to check it.")


def _flags(t: str, ratios: dict, peers: dict, signal: dict, checklist: dict, filings: tuple) -> list[dict]:
    flags = []
    # ---- filing evidence
    gc = checklist.get("going_concern", {})
    if gc.get("found"):
        flags.append(_flag("red_flag", "checklist",
                           "Going-concern language: the filings disclose substantial doubt about the company's "
                           "ability to continue operating."))
    for item in ("main_risks", "liquidity_debt", "outlook"):
        if checklist.get(item, {}).get("low_confidence"):
            flags.append(_flag("warning", "checklist", f"{CHECKLIST_NAMES[item]}: weak match in the filings, "
                                                       "needs analyst review."))
    seen = set()
    for item in CHECKLIST_ITEMS:
        for p in checklist.get(item, {}).get("passages", []):
            if p.get("injection_signals") and p["chunk_id"] not in seen:
                seen.add(p["chunk_id"])
                flags.append(_flag("warning", "filings", injection_message(p)))
    # ---- supervised model (what counts as a flag is part of the task description)
    tk = task(signal.get("task"))
    if signal.get("is_placeholder"):
        flags.append(_flag("warning", "signal", f"{tk['name']} is a placeholder (supervised model not delivered yet)."))
    elif not signal.get("available") and "error" not in signal:
        flags.append(_flag("info", "signal", signal.get("message", f"No {tk['name'].lower()} for this company.")))
    elif signal.get("reliability") == "low":
        flags.append(_flag("warning", "signal", f"{tk['name']} has low reliability: {signal.get('reliability_reason')}"))
    if signal.get("available") and not signal.get("is_placeholder") and signal.get("signal_class") in tk["flag_classes"]:
        level, msg = tk["flag_classes"][signal["signal_class"]]
        flags.append(_flag(level, "signal", msg))
    # ---- peer group
    for c in peers.get("caveats", []):
        flags.append(_flag("warning" if "reliability" in c.lower() or "borderline" in c.lower() else "info",
                           "peers", c))
    # ---- ratios
    for n in ratios.get("data_notes", []):
        flags.append(_flag("info", "ratios", f"Data note: {n}."))
    worse = [m["name"] for m in ratios.get("metrics", {}).values() if m.get("assessment") == "worse than peers"]
    if worse:
        flags.append(_flag("info", "ratios", "Bottom quartile of its peer cluster on: " + ", ".join(worse) + "."))
    # ---- data freshness
    newest_10k = next((f for f in filings if f["form_type"] == "10-K"), None)
    if newest_10k and ratios.get("data_as_of") and newest_10k["period_end"] > ratios["data_as_of"]:
        flags.append(_flag("warning", "ratios", f"Ratios are from the fiscal year ending {ratios['data_as_of']}; "
                                                f"the latest 10-K covers {newest_10k['period_end']}."))
    if t in config.TEST_CASES:
        flags.append(_flag("info", "universe", "Test case: only data and filings published before "
                                               f"{config.TEST_CASES[t]['filed_before']} are used (no look-ahead)."))
    order = {"red_flag": 0, "warning": 1, "info": 2}
    return sorted(flags, key=lambda f: order[f["level"]])


def _evidence(checklist: dict, results: dict, filings: tuple = ()) -> dict:
    passages = []
    for item in CHECKLIST_ITEMS:
        for p in checklist.get(item, {}).get("passages", []):
            if p["chunk_id"] not in passages:
                passages.append(p["chunk_id"])
    used = [name for name, res in results.items() if "error" not in res]
    tools_ok = used + (["checklist"] if "error" not in checklist else [])
    # the filing dates (as_of) are a citable fact too: T:filings (memo eval §12.5: true dates cited only as P:)
    return {"passages": passages, "tools": tools_ok + (["filings"] if filings else [])}


def run_screen(ticker: str) -> dict:
    """Every tool for one company, fixed order, no LLM. Raises tools.ToolInputError for unknown tickers."""
    t = tools.check_ticker(ticker)
    timings, errors = {}, []

    def timed(name, fn, *args):
        t0 = time.perf_counter()
        res, err = _step(fn, *args)
        timings[name] = round(time.perf_counter() - t0, 3)
        if err:
            errors.append(err)
        return res

    ratios = timed("ratios", tools.get_ratios, t)
    peers = timed("peers", tools.get_peer_group, t)
    signal = timed("signal", tools.get_model_signal, t)
    checklist = timed("checklist", run_checklist, t)
    checklist.pop("ticker", None)
    filings = filings_used(t)

    flags = _flags(t, ratios, peers, signal, checklist, filings)
    flags += [_flag("warning", "system", e) for e in errors]
    return {
        "ticker": t,
        "company": tools._company(t),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of": {"ratios": ratios.get("data_as_of"), "clusters": peers.get("data_as_of"),
                  "signal": signal.get("data_as_of"), "filings": list(filings)},
        "ratios": ratios,
        "peers": peers,
        "signal": signal,
        "checklist": checklist,
        "flags": flags,
        "evidence": _evidence(checklist, {"ratios": ratios, "peers": peers, "signal": signal}, filings),
        "versions": {"kmeans": peers.get("model_version"), "signal": signal.get("model_version"), "task": task()["key"],
                     "index": config.INDEX_VERSION, "embedding_model": config.EMBEDDING_MODEL},
        "timings_s": timings,
    }


def save_screen(bundle: dict) -> Path:
    SCREENS.mkdir(parents=True, exist_ok=True)
    path = SCREENS / f"{bundle['ticker']}.json"
    path.write_text(json.dumps(bundle, indent=1, ensure_ascii=False))
    return path


def summary(b: dict) -> str:
    """Short text view of a bundle (terminal / quick checks)."""
    r, p, d, c = b["ratios"], b["peers"], b["signal"], b["checklist"]
    lines = [f"{b['company']['name']} ({b['ticker']})  ratios as of {b['as_of']['ratios']}",
             f"  Filings: " + ", ".join(f"{f['form_type']} {f['fiscal_period']} {f['fiscal_year']} "
                                         f"(filed {f['filed_date']})" for f in b["as_of"]["filings"]),
             f"  Peer group: {p.get('cluster_label')}  nearest: "
             + ", ".join(x["ticker"] for x in p.get("nearest_peers", []))]
    for k in ("op_margin", "rev_growth", "debt_to_equity", "current_ratio", "fcf_margin"):
        m = r.get("metrics", {}).get(k)
        if m:
            fmt = (lambda v: "n/a" if v is None else f"{v:.1%}") if m["unit"] == "pct" else \
                  (lambda v: "n/a" if v is None else f"{v:.2f}x")
            lines.append(f"  {m['name']:<24}{fmt(m['value']):>9}  peers {fmt(m['cluster_median']):>9}  "
                         f"{m['assessment'] or ''}")
    lines.append(f"  {task(d.get('task'))['name']}: {d.get('signal_class')} ({d.get('probability')})"
                 + ("  [PLACEHOLDER]" if d.get("is_placeholder") else ""))
    for item in CHECKLIST_ITEMS:
        sec = c.get(item, {})
        ids = [x["chunk_id"] for x in sec.get("passages", [])]
        status = sec.get("status") or ("needs review" if sec.get("low_confidence") else "ok")
        lines.append(f"  {CHECKLIST_NAMES[item]:<20}{status:<32}{', '.join(ids[:3])}")
    lines.append("  Flags:")
    lines += [f"    [{f['level']}] {f['message']}" for f in b["flags"]] or ["    none"]
    lines.append(f"  Time: {sum(b['timings_s'].values()):.2f}s  {b['timings_s']}")
    return "\n".join(lines)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for tk in args or ["MSFT"]:
        try:
            bundle = run_screen(tk)
        except tools.ToolInputError as e:
            print(e)
            continue
        print(summary(bundle))
        if "--save" in sys.argv:
            print("  saved", save_screen(bundle).relative_to(config.ROOT))
        print()
