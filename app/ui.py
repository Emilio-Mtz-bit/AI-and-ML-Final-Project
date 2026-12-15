"""Rendering helpers shared by the tabs: citations, passages, memo, chat answers, number formats."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from agent.memo import fmt
from agent.prompts import MEMO_SECTIONS
from agent.tools import RATIOS
from contracts import parse_chunk_id

SECTION_SHORT = {"1A": "Risk factors", "MDA": "MD&A", "GC": "Going concern"}
FLAG_STYLE = {"red_flag": ("🔴", "Red flag"), "warning": ("⚠️", "Warning"), "info": ("ℹ️", "Note")}
ANSWER_TYPE = {"answer": ("Answer", "blue"), "not_covered": ("Not covered by the data", "gray"),
               "refusal": ("Declined", "orange"), "clarification": ("Needs clarification", "violet"),
               "error": ("Error", "red")}


LEGACY_SECTIONS = {"model_signal": "risk_signal"}   # memos saved before the supervised model was swappable


def ordinal(n) -> str:
    n = int(round(float(n)))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# ---------------------------------------------------------------- citations
def chunk_label(chunk_id: str) -> str:
    """MSFT_10Q_FY2026Q1_MDA_003 -> '10-Q FY2026 Q1 · MD&A #3'."""
    p = parse_chunk_id(chunk_id)
    if not p:
        return chunk_id
    form = f"{p['form'][:2]}-{p['form'][2]}"
    period = f"FY{p['fy']}" + (f" {p['q']}" if p["q"] else "")
    return f"{form} {period} · {SECTION_SHORT.get(p['sec'], p['sec'])} #{int(p['n'])}"


def cite(c: str, urls: dict[str, str]) -> str:
    """One citation as markdown: passage -> link to the filing on EDGAR, tool -> gray tag."""
    kind, _, ref = c.partition(":")
    if kind == "P":
        url = urls.get(ref)
        return f"[{chunk_label(ref)}]({url})" if url else f"`{chunk_label(ref)}`"
    return f":gray-background[tool: {ref}]"


def sentence_md(s: dict, urls: dict[str, str]) -> str:
    cites = " ".join(cite(c, urls) for c in s.get("citations", []))
    return f"- {s['text']}" + (f" <small>{cites}</small>" if cites else "")


# ---------------------------------------------------------------- numbers
def fmt_metric(m: dict) -> str:
    if m.get("not_meaningful"):
        return "n/m"
    return fmt(m.get("value"), m["unit"]) or "n/a"


def delta_vs_peers(m: dict) -> str | None:
    v, med = m.get("value"), m.get("cluster_median")
    if m.get("not_meaningful") or v is None or med is None:
        return None
    d = v - med
    return f"{d * 100:+.1f} pp vs peers" if m["unit"] == "pct" else f"{d:+.2f}x vs peers"


def delta_color(key: str) -> str:
    direction = RATIOS[key][2]
    return {1: "normal", -1: "inverse", 0: "off"}[direction]


def ratios_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for key, m in metrics.items():
        hist = {f"FY{fy}": ("n/m" if m["not_meaningful"] else fmt(v, m["unit"]) or "n/a")
                for fy, v in m["history"].items()}
        rows.append({"Ratio": m["name"], "Latest": fmt_metric(m),
                     "Cluster median": fmt(m["cluster_median"], m["unit"]) or "n/a",
                     "Nearest-peer median": fmt(m["nearest_peers_median"], m["unit"]) or "n/a",
                     "Percentile": m["cluster_percentile"], "Assessment": m["assessment"] or "", **hist})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- passages
def passage_card(p: dict, expanded: bool = False, show_score: bool = True) -> None:
    head = chunk_label(p["chunk_id"])
    if p.get("injection_signals"):
        head = "🛡️ " + head + " · contains text addressed to an AI"
    if show_score and p.get("score") is not None:
        head += f" · similarity {float(p['score']):.3f}"
    with st.expander(head, expanded=expanded):
        meta = [p.get("section_name") or SECTION_SHORT.get(p.get("section"), ""),
                p.get("subheading") or "", f"filed {p.get('filed_date')}" if p.get("filed_date") else ""]
        st.caption(" · ".join(x for x in meta if x))
        sigs = p.get("injection_signals") or []
        if sigs:
            kinds = ", ".join(dict.fromkeys(x["signal"] for x in sigs))
            st.warning(f"Possible prompt injection ({kinds}): \"{sigs[0]['excerpt']}\". "
                       "The AI was told to treat this as data and not follow it.", icon="🛡️")
        st.markdown(p.get("text", ""))
        ctx = p.get("context")
        if ctx and ctx.strip() != p.get("text", "").strip():   # "search small, read big": what the LLM read
            n = len(p.get("context_chunks", []))
            whole = "whole section" if p.get("context_is_whole_parent") else "part of a long section"
            st.caption(f"The AI read the surrounding {whole}: {n} passages, ~{p.get('context_tokens', 0):,} tokens")
            with st.container(height=260):
                st.markdown(ctx)
        if p.get("url"):
            st.markdown(f"[Open the filing on EDGAR ↗]({p['url']}) · `{p['chunk_id']}`")


def render_sources(sentences: list[dict], sources) -> None:
    """Passage cards for every filing passage cited in these sentences (first-cited first, no repeats), so
    each claim can be checked against the matched chunk AND the full section the AI read. About 30% of cited
    figures come from the section around the chunk (process log §12.5), so the chunk alone is not enough."""
    if sources is None:
        return
    ids = list(dict.fromkeys(c[2:] for s in sentences for c in s.get("citations", []) if c.startswith("P:")))
    cards = [p for p in (sources(cid) for cid in ids) if p]
    if not cards:
        return
    st.caption(f"Sources ({len(cards)}): open a passage to check the claims above")
    for p in cards:
        passage_card(p, show_score=False)


# ---------------------------------------------------------------- memo
def render_memo(rec: dict, urls: dict[str, str], note: str | None = None, sources=None) -> None:
    llm = rec.get("llm", {})
    src = "saved copy" if rec.get("from_cache") else "just generated"
    st.caption(f"Written by {llm.get('model', '?')} on {str(llm.get('generated_at', ''))[:10]} ({src}) · "
               f"{rec['stats']['kept']}/{rec['stats']['sentences']} sentences passed the citation check · "
               f"memo id `{rec['cache_key']}`")
    if note:
        st.warning(note, icon="🗂️")
    for key, title in MEMO_SECTIONS:
        st.markdown(f"**{title}**")
        sents = rec["sections"].get(key) or rec["sections"].get(LEGACY_SECTIONS.get(key, ""), [])
        if not sents:
            st.markdown("*Nothing in this section passed the citation check.*")
        st.markdown("\n".join(sentence_md(s, urls) for s in sents), unsafe_allow_html=True)
        render_sources(sents, sources)
    for issue in rec.get("coverage_issues", []):
        st.warning(issue)
    if rec.get("dropped") or rec.get("unverified_numbers"):
        with st.expander(f"Removed or flagged by the output check ({len(rec.get('dropped', []))} removed, "
                         f"{len(rec.get('unverified_numbers', []))} unverified numbers)"):
            for d in rec.get("dropped", []):
                st.markdown(f"- ~~{d['text']}~~ — *{d['reason']}*")
            for u in rec.get("unverified_numbers", []):
                st.markdown(f"- {u['text']} — number **{u['number']}** not found in the cited source")


# ---------------------------------------------------------------- chat answers
def render_answer(res: dict, urls: dict[str, str], sources=None) -> None:
    label, color = ANSWER_TYPE.get(res["answer_type"], (res["answer_type"], "gray"))
    st.badge(label, color=color)
    if res["sentences"]:
        st.markdown("\n".join(sentence_md(s, urls) for s in res["sentences"]), unsafe_allow_html=True)
        render_sources(res["sentences"], sources)
    else:
        st.markdown(f"*{res.get('error') or 'No answer passed the citation check.'}*")
    if res.get("stop") and res["stop"] != "complete":
        st.caption(f"Stopped early ({res['stop'].replace('_', ' ')}); the answer may be incomplete.")
    for w in res.get("injection_flags", []):
        st.warning(w, icon="🛡️")
    for a in res.get("advice_flags", []):
        st.warning(f"Advice-like wording flagged for review: {a}")
    with st.expander(f"How this answer was built · {res['tool_calls']} tool calls, {res['llm_calls']} model "
                     f"calls, {res['tokens']:,} tokens, ~${res['cost_usd_estimate']}, {res['seconds']} s"):
        render_trace(res["trace"])
        for d in res.get("dropped", []):
            st.markdown(f"- removed: ~~{d['text']}~~ — *{d['reason']}*")
        for u in res.get("unverified_numbers", []):
            st.markdown(f"- unverified number **{u['number']}**: {u['text']}")


def render_trace(trace: list[dict]) -> None:
    rows = []
    for t in trace:
        if t["type"] == "llm":
            what = ("asks for " + ", ".join(t["tool_requests"])) if t["tool_requests"] else "writes the answer"
            rows.append({"Step": t["step"], "Kind": "model", "What": f"{t['model']} {what}",
                         "Detail": f"{t['input_tokens']:,} in ({t['cache_read_tokens']:,} cached) / "
                                   f"{t['output_tokens']:,} out", "Seconds": t["seconds"]})
        else:
            args = ", ".join(f"{k}={v}" for k, v in t["input"].items())
            rows.append({"Step": t["step"], "Kind": "tool", "What": f"{t['tool']}({args})",
                         "Detail": t["summary"], "Seconds": t["seconds"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
