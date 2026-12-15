"""Company Health Analyst: Streamlit app (technical_proposal.md §9).

The app computes nothing heavy: it reads the teammates' files and the filing index, and calls our own
functions (run_screen, write_memo, ChatSession, search). Run from the project folder:

    .venv-rag/bin/streamlit run app/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from agent import tools  # noqa: E402
from contracts import task  # noqa: E402
from agent.agent import ChatSession  # noqa: E402
from agent.memo import MEMOS, MemoError, cache_key, write_memo  # noqa: E402
from agent.workflow import CHECKLIST_ITEMS, CHECKLIST_NAMES, run_screen  # noqa: E402
from rag.injection import scan as scan_injection  # noqa: E402
from rag.retriever import PASSAGE_FIELDS, get_retriever  # noqa: E402

import charts  # noqa: E402
import evaluation  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="Company Health Analyst", page_icon="📊", layout="wide")
st.markdown("""<style>
  .block-container {padding-top: 2.2rem; max-width: 1400px}
  div[data-testid="stMetricValue"] {font-size: 1.6rem}
  small a {text-decoration: none}
</style>""", unsafe_allow_html=True)

KEY_METRICS = ("op_margin", "gross_margin", "rev_growth", "fcf_margin", "debt_to_equity", "current_ratio")
EXAMPLE_QUESTIONS = ("What are the main risks management highlights in the latest filings?",
                     "How does its debt compare with its nearest peers?",
                     "What does management say about liquidity and funding needs?")
for k in ("memos", "memo_notes", "chats", "history"):
    st.session_state.setdefault(k, {})


# ================================================================ cached data
@st.cache_resource(show_spinner="Loading the embedding model and filing index…")
def retriever():
    return get_retriever()


@st.cache_data(show_spinner=False)
def universe() -> pd.DataFrame:
    return tools.universe()


@st.cache_data(show_spinner=False)
def clusters() -> pd.DataFrame:
    return tools.clusters()


@st.cache_data(show_spinner="Running the fixed workflow (ratios, peers, model signal, filing checklist)…")
def _screen(ticker: str, scores_mtime: float) -> dict:
    retriever()
    return run_screen(ticker)


def screen(ticker: str) -> dict:
    """Re-run when the supervised score file changes (new model or re-scored companies)."""
    path = config.scores_path()
    return _screen(ticker, path.stat().st_mtime if path.exists() else 0.0)


@st.cache_data(show_spinner=False)
def _unsupervised(mtime: float) -> dict | None:
    return evaluation.unsupervised_results()


def unsupervised() -> dict | None:
    nb = config.UNSUPERVISED_NOTEBOOK
    return _unsupervised(nb.stat().st_mtime) if nb.exists() else None


@st.cache_data(show_spinner=False)
def _supervised(mtime: float) -> dict | None:
    return evaluation.supervised_results()


def supervised() -> dict | None:
    """The supervised notebook's saved results, re-read when the teammate re-runs the notebook."""
    nb = config.SUPERVISED_NOTEBOOK
    return _supervised(nb.stat().st_mtime) if nb.exists() else None


@st.cache_data(show_spinner=False)
def chunk_urls() -> dict[str, str]:
    return retriever().chunks["url"].to_dict()


def source_lookup(bundle: dict):
    """Citation ID -> passage card data (matched chunk + the section the AI read), for the Sources lists.
    Checklist passages and going-concern snippets come from the screen; any other chunk (e.g. found by the
    chat's own searches, also for other companies) is rebuilt from the index."""
    known = {p["chunk_id"]: p for item in bundle["checklist"].values() if isinstance(item, dict)
             for p in item.get("passages", []) + item.get("other_mentions", [])}

    def get(cid: str) -> dict | None:
        if cid in known:
            return known[cid]
        r = retriever()
        if cid not in r.chunks.index:
            return None
        row = r.chunks.loc[cid]
        p = {f: (row[f].item() if hasattr(row[f], "item") else row[f]) for f in PASSAGE_FIELDS}
        p["text"] = row["text"]
        p.update(r.context(cid))
        p["injection_signals"] = scan_injection(p["context"])
        return p
    return get


def url_map(bundle: dict) -> dict[str, str]:
    """chunk_id -> EDGAR URL, including going-concern snippets (not in the index)."""
    urls = dict(chunk_urls())
    gc = bundle["checklist"].get("going_concern", {})
    for p in gc.get("passages", []) + gc.get("other_mentions", []):
        urls[p["chunk_id"]] = p.get("url")
    return urls


def memo_cached(bundle: dict) -> bool:
    return (MEMOS / f"{cache_key(bundle)}.json").exists()


def older_memo(ticker: str) -> dict | None:
    files = sorted(MEMOS.glob(f"{ticker}_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None
    rec = json.loads(files[0].read_text())
    rec["from_cache"] = True
    return rec


def load_memo(ticker: str, refresh: bool = False) -> None:
    try:
        st.session_state.memos[ticker] = write_memo(ticker, refresh=refresh)
        st.session_state.memo_notes.pop(ticker, None)
    except Exception as e:  # noqa: BLE001 - demo-safe: fall back to the last saved memo
        old = older_memo(ticker)
        if old:
            st.session_state.memos[ticker] = old
            st.session_state.memo_notes[ticker] = (f"Live generation failed ({type(e).__name__}: {e}). Showing the "
                                                   "last saved memo, which may use older data.")
        else:
            st.session_state.memo_notes[ticker] = f"Memo could not be generated: {type(e).__name__}: {e}"


def api_ready() -> bool:
    return bool(config.ANTHROPIC_API_KEY)


# ================================================================ sidebar
uni = universe()
tickers = sorted(uni.index)
with st.sidebar:
    st.markdown("### 📊 Company Health Analyst")
    st.caption(f"First-pass health screening for US-listed tech companies: peers, {task()['name'].lower()} and "
               "cited filing evidence.")
    ticker = st.selectbox("Company", tickers, index=tickers.index("INTC") if "INTC" in tickers else 0,
                          format_func=lambda t: f"{t} · {uni.at[t, 'name']}"
                                                + ("  (test case)" if uni.at[t, "role"] == "test_case" else ""))
    st.divider()
    st.markdown("**System**")
    st.markdown(f"{'🟢' if api_ready() else '🔴'} Claude API {'connected' if api_ready() else 'key missing'}")
    st.caption(f"LLM `{config.LLM_MODEL}` · embeddings `{config.EMBEDDING_MODEL.split('/')[-1]}` · "
               f"index `{config.INDEX_VERSION}` · {len(uni)} companies")
    st.divider()
    st.caption("Draft analysis generated from public SEC filings and financial ratios. Not investment advice: "
               "the analyst makes the call.")

b = screen(ticker)
urls = url_map(b)
sources = source_lookup(b)
co = b["company"]
tab_overview, tab_peers, tab_filings, tab_how = st.tabs(
    ["Overview", "Peer map", "Ask the filings", "How it works"])


# ================================================================ 1. Overview
def flags_block(flags: list[dict]) -> None:
    main = [f for f in flags if f["level"] != "info"]
    info = [f for f in flags if f["level"] == "info"]
    for f in main:
        icon, label = ui.FLAG_STYLE[f["level"]]
        (st.error if f["level"] == "red_flag" else st.warning)(f"**{label}** ({f['source']}): {f['message']}",
                                                               icon=icon)
    if info:
        with st.expander(f"ℹ️ {len(info)} note{'s' if len(info) > 1 else ''} on the data"):
            st.markdown("\n".join(f"- *{f['source']}*: {f['message']}" for f in info))


def peer_card(p: dict) -> None:
    with st.container(border=True):
        st.caption("PEER GROUP (unsupervised)")
        st.markdown(f"#### {p['cluster_label']}")
        stab = "n/a" if p["cluster_stability"] is None else f"{p['cluster_stability']:.2f}"
        st.markdown(f"{p['cluster_size']} companies · stability {stab}")
        st.markdown("Nearest peers: " + ", ".join(f"**{x['ticker']}**" for x in p["nearest_peers"]))
        prof = ", ".join(f"{x['direction']} {x['name'].lower()}" for x in p["cluster_profile"])
        st.caption(f"Cluster profile: {prof}")


TONE_COLOR = {"good": "green", "neutral": "gray", "bad": "red"}


def signal_card(d: dict) -> None:
    """The supervised model's output. Title, classes and wording come from the task (contracts.TASKS), so the
    card works for whatever the model predicts."""
    tk = task(d.get("task"))
    with st.container(border=True):
        st.caption(tk["card_title"])
        if "error" in d or not d.get("available"):
            st.markdown("#### n/a")
            st.caption(d.get("message") or d.get("error", ""))
            return
        st.markdown(f"#### :{TONE_COLOR[d.get('class_tone', 'neutral')]}[{d['signal_class']}]")
        line = f"**{d['probability']:.1%}** {tk['prob_label']}"
        if d.get("score_pctile") is not None:
            line += f" · {ui.ordinal(d['score_pctile'])} percentile of recent filings"
        st.markdown(line)
        if d["is_placeholder"]:
            st.badge("Placeholder: model not delivered yet", icon="⚠️", color="orange")
        elif d["reliability"] == "low":
            st.badge("Low reliability", icon="⚠️", color="orange", help=d["reliability_reason"])
        effect = {"up": f"↑ {tk['driver_up']}", "down": f"↓ {tk['driver_down']}"}
        rows = []
        for x in d["top_drivers"]:
            name = x.get("label") or tools.RATIOS.get(x["feature"], (x["feature"],))[0]
            detail = ", ".join(v for v in (x.get("value"), f"{ui.ordinal(x['peer_percentile'])} pct. vs peers"
                                           if x.get("peer_percentile") is not None else None) if v)
            rows.append(f"- **{name}**" + (f" ({detail})" if detail else "") + f": {effect[x['effect']]}")
        st.markdown("Top drivers\n" + "\n".join(rows))
        when = f"scored filing {d['data_as_of']}" + (f" (quarter ending {d['period_end']})" if d.get("period_end") else "")
        st.caption(f"Model `{d['model_version']}` · {when}")
        if not d["is_placeholder"]:
            with st.popover("How much to trust this?", width="stretch"):
                st.markdown(f"**The question:** {tk['question']}")
                if d.get("model_evidence"):
                    st.markdown(f"**Track record:** {d['model_evidence']}")
                if d.get("class_rule"):
                    st.markdown(f"**Classes:** {d['class_rule']}.")
                if d["reliability_reason"]:
                    st.markdown(f"**Reliability:** {d['reliability']}: {d['reliability_reason']}.")
                if d.get("story_effects"):
                    st.markdown("**Push by feature group** (change in log-odds vs. a median peer): "
                                + ", ".join(f"{k} {v:+.3f}" for k, v in d["story_effects"].items()))
                st.caption("A statistical model's output, not a forecast or investment advice.")


def scored_coverage() -> None:
    """Every company's current model output, so the demo can show the whole universe at a glance."""
    tk = task()
    sc = tools.scores().reset_index()
    meta = tools.scores_meta()
    st.markdown(f"##### What the app shows: {tk['name'].lower()} for every company")
    if meta:
        tr = meta["training"]
        st.caption(f"`{meta['model_version']}`: {meta['model']}. Retrained on all {tr['filings']:,} labelled filings of "
                   f"{tr['companies']} companies ({tr['from']} to {tr['to']}); a re-run of the notebook's split gives "
                   f"holdout AUC {meta['reproduced_holdout_auc']:.4f}, as the notebook reports. Each company's newest "
                   f"filing is ranked against peers that filed in the previous 3 months, then scored. "
                   f"Classes: {meta['class_rule']}.")
    counts = sc["signal_class"].replace("", "not scored").value_counts()
    cols = st.columns(len(counts) + 1)
    for col, (k, v) in zip(cols, counts.items()):
        col.metric(k, int(v))
    cols[-1].metric("Low reliability", int((sc["reliability"] == "low").sum()),
                    help="Mostly companies outside the model's training data, scored against the training "
                         "companies as peers.")
    show = sc.assign(name=sc["ticker"].map(uni["name"]))
    cols_ = [c for c in ("ticker", "name", "signal_class", "prob", "score_pctile", "data_as_of", "reliability",
                         "reliability_reason") if c in show]
    st.dataframe(show[cols_].sort_values("prob", ascending=False), hide_index=True, width="stretch", height=280,
                 column_config={"prob": st.column_config.ProgressColumn("Probability", min_value=0.4,
                                                                        max_value=0.7, format="%.3f"),
                                "score_pctile": st.column_config.NumberColumn("Percentile", format="%d"),
                                "signal_class": "Class", "data_as_of": "Scored filing",
                                "reliability_reason": "Why low reliability"})
    st.caption("Probabilities sit close to 50% for every company: with a weak signal the model never becomes "
               "confident, which is why the classes use rank (top / bottom 10%) rather than a probability cut-off.")


def checklist_card(c: dict) -> None:
    with st.container(border=True):
        st.caption("FILING CHECKLIST (RAG)")
        for item in CHECKLIST_ITEMS:
            sec = c.get(item, {})
            if item == "going_concern":
                ok = not sec.get("found")
                status = sec.get("status", "")
            else:
                ok = not sec.get("low_confidence")
                status = f"{len(sec.get('passages', []))} passages" + ("" if ok else ", weak match")
            icon = "🔴" if item == "going_concern" and not ok else ("✅" if ok else "⚠️")
            st.markdown(f"{icon} **{CHECKLIST_NAMES[item]}**: {status}")


with tab_overview:
    title = f"{co['name']} ({b['ticker']})"
    st.markdown(f"## {title}")
    filings = " · ".join(f"{f['form_type']} {f['fiscal_period']} {f['fiscal_year']} (filed {f['filed_date']})"
                         for f in b["as_of"]["filings"])
    st.caption(f"{co['sub_industry']} · ratios for the fiscal year ending {b['as_of']['ratios']} · filings: {filings}"
               + (" · **test case** (no look-ahead)" if co["is_test_case"] else ""))

    flags_block(b["flags"])

    c1, c2, c3 = st.columns(3)
    with c1:
        peer_card(b["peers"])
    with c2:
        signal_card(b["signal"])
    with c3:
        checklist_card(b["checklist"])

    st.markdown("#### Key ratios vs. peer cluster")
    metrics = b["ratios"]["metrics"]
    cols = st.columns(3) + st.columns(3)
    for col, key in zip(cols, KEY_METRICS):
        m = metrics[key]
        pct = m.get("cluster_percentile")
        col.metric(m["name"], ui.fmt_metric(m), ui.delta_vs_peers(m), delta_color=ui.delta_color(key),
                   help=f"Cluster median {ui.fmt(m['cluster_median'], m['unit']) or 'n/a'}"
                        + (f"; percentile {pct} within the cluster" if pct is not None else ""), border=True)
    with st.expander("All 14 ratios, history and position within the cluster"):
        left, right = st.columns([3, 2])
        left.dataframe(ui.ratios_table(metrics), hide_index=True, width="stretch")
        right.plotly_chart(charts.percentile_strip(metrics), width="stretch",
                           config={"displayModeBar": False})
        st.caption(b["ratios"]["method"])

    with st.expander("Filing evidence behind the checklist"):
        for item in CHECKLIST_ITEMS:
            sec = b["checklist"].get(item, {})
            st.markdown(f"**{CHECKLIST_NAMES[item]}** — *{sec.get('query', '')}*")
            if sec.get("low_confidence") and item != "going_concern":
                st.caption("Weak match (top similarity below the review threshold): needs analyst review.")
            for p in sec.get("passages", []):
                ui.passage_card(p)
            if item == "going_concern" and not sec.get("passages"):
                st.caption(f"{sec.get('status', '')}. Filings scanned: "
                           + ", ".join(f"{f['form_type']} {f['fiscal_period']} {f['fiscal_year']}"
                                       for f in sec.get("filings_scanned", [])))

    # ---------------------------------------------------------------- memo
    st.divider()
    st.markdown("### Health memo")
    rec = st.session_state.memos.get(ticker)
    note = st.session_state.memo_notes.get(ticker)
    if rec is None and memo_cached(b):
        load_memo(ticker)
        rec, note = st.session_state.memos.get(ticker), st.session_state.memo_notes.get(ticker)
    if rec is None:
        st.markdown("One LLM call writes a memo from the results above. Every sentence must cite a tool result or "
                    "a filing passage; uncited sentences are removed by code.")
        if note:
            st.error(note)
        if st.button("Generate memo", type="primary", disabled=not api_ready(),
                     help="About 20–40 seconds and ~$0.10. Saved, so the next view is instant."):
            with st.spinner("Writing the memo (one LLM call, then the citation check)…"):
                load_memo(ticker)
            st.rerun()
    else:
        ui.render_memo(rec, urls, note, sources)
        cols = st.columns([1, 5])
        if cols[0].button("Regenerate", disabled=not api_ready(), help="New LLM call (~$0.10)."):
            with st.spinner("Writing the memo…"):
                load_memo(ticker, refresh=True)
            st.rerun()
        cols[1].caption("Draft generated by AI from public filings. Not investment advice. "
                        "Verify cited passages before relying on them.")

    # ---------------------------------------------------------------- chat
    st.divider()
    st.markdown("### Follow-up questions")
    st.caption(f"The agent picks tools (ratios, peers, comparisons, {task()['name'].lower()}, filing search), at most "
               f"{config.MAX_TOOL_CALLS} calls per question. Answers keep only sentences that cite what the "
               "tools returned.")
    history = st.session_state.history.setdefault(ticker, [])
    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            ui.render_answer(turn["result"], urls, sources)

    pending = None
    if not history:
        ex_cols = st.columns(len(EXAMPLE_QUESTIONS))
        for i, (col, q) in enumerate(zip(ex_cols, EXAMPLE_QUESTIONS)):
            if col.button(q, key=f"ex_{ticker}_{i}", disabled=not api_ready(), width="stretch"):
                pending = q
    question = st.chat_input(f"Ask about {co['name']}…", key=f"chat_{ticker}", disabled=not api_ready())
    question = question or pending
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.status("Working: the agent is choosing and running tools…", expanded=False) as status:
                    if ticker not in st.session_state.chats:
                        status.update(label="Starting the session (company context, memo)…")
                        st.session_state.chats[ticker] = ChatSession(
                            ticker, use_memo=ticker in st.session_state.memos)
                    res = st.session_state.chats[ticker].ask(question)
                    status.update(label=f"Done in {res['seconds']} s", state="complete")
                history.append({"question": question, "result": res})
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"The chat failed: {type(e).__name__}: {e}")


# ================================================================ 2. Peer map
with tab_peers:
    p = b["peers"]
    near = [x["ticker"] for x in p["nearest_peers"]]
    st.markdown(f"## Where {co['name']} sits among {len(uni)} tech companies")
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(charts.peer_map(clusters(), uni["name"], ticker, near), width="stretch",
                        config={"displayModeBar": False})
        axes = p["map_position"]["axes"]
        st.caption("Companies plotted on the first two principal components of their standardized ratios. "
                   f"{axes[0]}. {axes[1]}. Hover a point for details.")
    with right:
        with st.container(border=True):
            st.caption("PEER CLUSTER")
            st.markdown(f"#### {p['cluster_label']}")
            st.markdown(f"{p['cluster_size']} companies used to fit the clusters · model `{p['model_version']}`")
            st.markdown("**What makes this cluster distinctive** (average z-score vs. the universe)")
            st.dataframe(pd.DataFrame([{"Ratio": x["name"], "Level": x["direction"], "z": x["z"]}
                                       for x in p["cluster_profile"]]), hide_index=True, width="stretch")
            for c in p["caveats"]:
                st.warning(c, icon="⚠️")
            with st.expander(f"All {p['cluster_size']} members"):
                st.markdown(", ".join(f"{t} ({uni.at[t, 'name']})" for t in p["cluster_members"]))

    st.markdown("#### Compare two companies")
    c1, c2, c3 = st.columns([1, 1, 1])
    other_default = near[0] if near else tickers[0]
    other = c1.selectbox("Compare with", [t for t in tickers if t != ticker],
                         index=[t for t in tickers if t != ticker].index(other_default),
                         format_func=lambda t: f"{t} · {uni.at[t, 'name']}" + (" (nearest peer)" if t in near else ""))
    metric = c2.selectbox("Ratio", list(tools.RATIOS), index=list(tools.RATIOS).index("op_margin"),
                          format_func=lambda k: tools.RATIOS[k][0])
    cmp = tools.compare_companies([ticker, other], metric, years=3)
    med = b["ratios"]["metrics"][metric]["cluster_median"]
    st.plotly_chart(charts.ratio_trend(cmp, med, f"{ticker}'s cluster median (latest year)"), width="stretch",
                    config={"displayModeBar": False})
    if cmp.get("note"):
        st.caption(cmp["note"])
    with st.expander("Side-by-side table of all ratios (latest fiscal year)"):
        ra, rb = tools.get_ratios(ticker), tools.get_ratios(other)
        st.dataframe(pd.DataFrame([{"Ratio": m["name"], ticker: ui.fmt_metric(m),
                                    other: ui.fmt_metric(rb["metrics"][k]),
                                    f"{ticker} cluster median": ui.fmt(m["cluster_median"], m["unit"]) or "n/a"}
                                   for k, m in ra["metrics"].items()]), hide_index=True, width="stretch")
        st.caption(f"{ticker}: fiscal year ending {ra['data_as_of']} · {other}: fiscal year ending {rb['data_as_of']}")


# ================================================================ 3. Ask the filings
with tab_filings:
    st.markdown("## Ask the filings")
    st.caption("Search the latest 10-K and 10-Q (Risk Factors and MD&A) directly: no LLM, just retrieval. "
               "Useful to check what the memo and the agent are citing.")
    with st.form("search"):
        c1, c2 = st.columns([1, 3])
        s_ticker = c1.selectbox("Company", tickers, index=tickers.index(ticker),
                                format_func=lambda t: f"{t} · {uni.at[t, 'name']}")
        query = c2.text_input("Question", placeholder="e.g. exposure to export controls on China sales")
        c3, c4, c5, c6 = st.columns(4)
        section = c3.selectbox("Section", ["Both", "Risk factors", "MD&A"])
        form = c4.selectbox("Filing", ["Both", "10-K", "10-Q"])
        mode = c5.selectbox("Retrieval", ["hybrid", "dense", "bm25"],
                            help="hybrid = dense embeddings + BM25 keywords, fused with Reciprocal Rank Fusion")
        k = c6.slider("Passages", 3, 10, config.TOP_K)
        go_search = st.form_submit_button("Search", type="primary")
    if go_search and query.strip():
        res = retriever().search(query, s_ticker, section={"Both": None, "Risk factors": "1A", "MD&A": "MDA"}[section],
                                 form_type=None if form == "Both" else form, k=k, mode=mode)
        if not res["passages"]:
            st.info(res.get("note", "No passages found."))
        else:
            m1, m2 = st.columns([1, 3])
            m1.metric("Top similarity", f"{res['top_score']:.3f}",
                      help=f"Cosine similarity of the best passage. Below {config.LOW_CONFIDENCE_SCORE} = weak match.")
            if res["low_confidence"]:
                m2.warning(f"Weak match: the best passage scores below {config.LOW_CONFIDENCE_SCORE}. The filings may "
                           "not discuss this; treat results with care.", icon="⚠️")
            else:
                m2.success(f"Good match: the best passage scores above the {config.LOW_CONFIDENCE_SCORE} review "
                           "threshold. Still read the passages.", icon="✅")
            if mode == "hybrid":
                st.caption("Order comes from Reciprocal Rank Fusion of the dense and BM25 rankings, so the passage "
                           "with the highest similarity is not always first.")
            for p in res["passages"]:
                ui.passage_card(p, expanded=p["rank"] <= 2)
    elif go_search:
        st.info("Type a question first.")


# ================================================================ 4. How it works
with tab_how:
    st.markdown("## How it works")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
      color="#c9ced6", fillcolor="#f4f6f9"]; edge [color="#666666", fontname="Helvetica", fontsize=9];
      subgraph cluster_off { label="Offline (run once per quarter)"; fontname="Helvetica"; fontsize=11; color="#e7e7e7";
        edgar [label="SEC EDGAR\\nXBRL financials + 10-K/10-Q"]; ratios [label="Ratios\\n14 per company"];
        clus [label="Peer clusters\\nPCA + k-means"]; sup [label="Supervised model\\nbeat the S&P 500?"];
        idx [label="Filing index\\nchunks + bge-small + BM25"];
        edgar -> ratios -> clus; ratios -> sup; edgar -> idx; }
      subgraph cluster_on { label="Online (this app)"; fontname="Helvetica"; fontsize=11; color="#e7e7e7";
        wf [label="Fixed workflow\\nall tools, no LLM", fillcolor="#e3eefc", color="#257de0"];
        memo [label="Memo\\n1 LLM call + citation check", fillcolor="#e3eefc", color="#257de0"];
        agent [label="Agent chat\\ntool loop + limits", fillcolor="#e3eefc", color="#257de0"];
        dash [label="Dashboard"]; wf -> dash; wf -> memo -> agent; }
      clus -> wf; sup -> wf; idx -> wf; idx -> agent [label="search_filings"]; ratios -> agent [label="tools"];
      agent -> audit [label="every turn"]; memo -> audit; audit [label="Audit log"];
    }""", width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Data and versions")
        n_filings = len(list(config.SECTIONS.glob("*.json")))
        v = b["versions"]
        st.dataframe(pd.DataFrame([
            ("Universe", f"{len(uni)} US-listed tech companies ({(uni.role == 'test_case').sum()} bankruptcy test cases)"),
            ("Ratios", f"{len(tools.ratios())} company-years, 14 ratios each"),
            ("Filings indexed", f"{n_filings} filings, {len(retriever().chunks):,} chunks"),
            ("Peer model", v["kmeans"]),
            ("Supervised model", f"{v['signal']} · task `{v['task']}`"
             + (" (placeholder)" if str(v["signal"]).startswith("fake") else "")),
            ("Filing index", f"{v['index']} · {v['embedding_model']}"),
            ("LLM", f"{config.LLM_MODEL} (memo effort {config.MEMO_EFFORT}, chat {config.CHAT_EFFORT})"),
        ], columns=["Component", "Value"]), hide_index=True, width="stretch")
    with c2:
        st.markdown("#### Guardrails")
        st.markdown(f"""
- **Citations enforced by code:** a sentence survives only if it cites a tool result or passage actually returned.
- **Numbers checked:** figures must match the formatted tool output or the cited passage.
- **Agent limits per question:** {config.MAX_TOOL_CALLS} tool calls, {config.MAX_LLM_CALLS} model calls,
  {config.QUESTION_TIMEOUT_S} s, {config.QUESTION_TOKEN_CAP:,} tokens.
- **Weak retrieval flagged:** top similarity below {config.LOW_CONFIDENCE_SCORE} → "needs analyst review"
  (catches off-topic questions; on-topic but undisclosed facts rely on the citation check).
- **Filing text is untrusted:** passages are escaped and fenced, and text addressed to an AI is flagged 🛡️.
- **No advice:** the prompt forbids it and advice-like wording is flagged.
- **No look-ahead** for bankruptcy test cases; **audit log** of every memo and chat turn.""")

    st.markdown("#### Unsupervised model: financial peer groups")
    st.markdown(
        "Companies are grouped by **how they make money and how healthy their finances are**, not by industry "
        "label: 10 ratios from each company's latest fiscal year → outliers capped (winsorized) → standardized → "
        "PCA → K-means. Each company also gets its 5 nearest peers in PCA space, a stability score, and an "
        "outlier check. The groups feed the peer comparisons in the Overview, the memo and the chat.")
    uns = unsupervised()
    if uns is None:
        st.info(f"Executed unsupervised notebook not found at `{config.UNSUPERVISED_NOTEBOOK.relative_to(ROOT)}` "
                "(run `scripts/run_unsupervised_notebook.py`).", icon="🧩")
    else:
        st.dataframe(evaluation.unsupervised_metrics(uns), hide_index=True, width="stretch")
        st.caption("ARI (adjusted Rand index) compares two groupings: 1 = identical, 0 = no more alike than "
                   "chance. Silhouette compares how close each company is to its own group vs. the next group "
                   "(1 = perfectly separated). Read from the locally executed copy of the teammate's notebook, "
                   "the run that produced the clusters this app uses.")
        g1, g2 = st.columns(2)
        if uns.get("k_scan") is not None:
            g1.markdown("**Choosing k: silhouette and elbow**")
            g1.plotly_chart(charts.k_scan(uns["k_scan"], uns.get("k")), width="stretch")
        if uns.get("pca") is not None:
            g2.markdown("**PCA: variance kept**")
            g2.plotly_chart(charts.pca_variance(uns["pca"], uns.get("n_pcs")), width="stretch")
        st.caption("The silhouette curve is almost flat (0.21–0.25): the companies form overlapping groups, not "
                   "clean islands. That is why the app shows a stability score and the nearest peers next to "
                   "every cluster name instead of presenting the cluster as a hard fact.")
        cl = clusters()
        prof = tools.cluster_profiles()
        fit = cl[cl.fitted.astype(bool)]                 # the companies that built the clusters
        placed = cl[~cl.fitted.astype(bool)]             # bankruptcy test cases, assigned afterwards
        st.dataframe(pd.DataFrame([{
            "Cluster": lab, "Companies (fitted)": int((fit.cluster_label == lab).sum()),
            "Test cases placed here": ", ".join(sorted(placed.index[placed.cluster_label == lab])) or "—",
            "Distinctive ratios": ", ".join(f"{x['direction']} {x['name'].lower()}" for x in prof.get(lab, [])),
            "Borderline (stability < 0.7)": int(((fit.cluster_label == lab) & (fit.cluster_stability < 0.7)).sum()),
        } for lab in fit.cluster_label.value_counts().index]), hide_index=True, width="stretch")
        st.caption(f"Clusters were fit on {len(fit)} companies; the {len(placed)} bankruptcy test cases "
                   f"({', '.join(sorted(placed.index))}) were placed afterwards with the saved model and did not "
                   "shape the groups. "
                   f"{int(fit.low_reliability.sum())} fitted companies are outliers (low reliability), and "
                   f"{int(placed.low_reliability.sum())} test cases are far from every cluster centre; for those, the "
                   "nearest peers are the better benchmark.")
        with st.expander("Cluster profiles (median of each ratio) and how each name was chosen"):
            if uns.get("medians") is not None:
                med = uns["medians"].copy()
                if uns.get("names"):
                    med.index = [uns["names"].get(int(c), c) for c in med.index]
                st.dataframe(med.rename_axis("Cluster").reset_index(), hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(c, format="%.3f")
                                            for c in med.columns if c != "n_companies"})
                st.caption("Medians in original units (0.674 = 67.4%). Names are matched to clusters by profile "
                           "(e.g. high margins + high ROA → \"Profitable tech leaders\"), not by cluster number, "
                           "so they survive a re-run that renumbers the clusters.")
        with st.expander("Robustness: Ward agreement, stability per cluster, DBSCAN outliers"):
            r1, r2 = st.columns(2)
            if uns.get("ward_table") is not None:
                r1.markdown("**K-means (rows) vs. Ward (columns)**")
                r1.dataframe(uns["ward_table"].rename_axis("K-means cluster").reset_index(), hide_index=True,
                             width="stretch")
            if uns.get("stability") is not None:
                r2.markdown("**Stability per cluster (share of 200 subsample runs a member stays with its "
                            "group)**")
                r2.dataframe(uns["stability"], hide_index=True, width="stretch")
            if uns.get("outliers") is not None:
                st.markdown("**DBSCAN outliers**")
                st.dataframe(uns["outliers"].rename_axis("Ticker").reset_index(), hide_index=True,
                             width="stretch")
        if uns.get("test_cases") is not None:
            with st.expander("Bankruptcy test cases: would the peer model have flagged them?"):
                tc = uns["test_cases"][[c for c in ("cluster_label", "nearest_peers", "distance_to_centre",
                                                    "far_from_cluster", "features_outside_training_range")
                                        if c in uns["test_cases"]]]
                st.dataframe(tc.rename_axis("Ticker").reset_index(), hide_index=True, width="stretch")
                st.caption("Last annual numbers before Chapter 11, placed with the saved model (not refit). Both "
                           "land far from every cluster centre with ratios outside the training range: the peer "
                           "model can't predict distress, but it does mark them as unlike any healthy group.")
        if uns.get("error"):
            st.warning(f"Part of the notebook output could not be read ({uns['error']}).")

    st.markdown("#### Supervised model: will the stock beat the S&P 500 after a filing?")
    sup = supervised()
    if sup is None:
        st.info(f"Supervised notebook not found at `{config.SUPERVISED_NOTEBOOK.relative_to(ROOT)}`.", icon="🧩")
    else:
        st.markdown(
            "After each 10-K or 10-Q, the model predicts whether the stock's return over the next **63 trading "
            "days** (about one quarter, starting the day after the filing) beats SPY's. Features are 27 SEC and "
            "price signals in four groups (Quality, Growth & surprise, Value, Market behaviour), each ranked "
            "against peers that filed in the previous 3 months. Tested **walk-forward**: one validation year at a "
            "time (2015–2022), always trained only on earlier filings with a 95-day gap, then a 2023+ holdout "
            "used once.")
        notes = [x for x in (sup.get("data_note"), sup.get("dataset_note", "").splitlines()[-1]
                             if sup.get("dataset_note") else None, sup.get("holdout_note")) if x]
        if notes:
            st.caption(" · ".join(notes))
        sb = evaluation.supervised_scoreboard(sup)
        if sb is not None:
            st.dataframe(sb, hide_index=True, width="stretch", column_config={
                **{c: st.column_config.NumberColumn(c, format="%.3f")
                   for c in ("CV AUC (8 years)", "Holdout AUC", "p-value", "Brier")},
                **{c: st.column_config.NumberColumn(c, format="percent")
                   for c in ("Top 10% vs SPY", "Bottom 10% vs SPY", "Top − bottom")}})
            st.caption(
                "AUC = chance a random winner is ranked above a random loser (0.5 = coin flip). The interval "
                "resamples whole quarters; the p-value shuffles holdout labels within each quarter. Brier scores "
                "the probabilities (lower is better; always guessing the base rate gives 0.251). Top / bottom "
                "10% = average return vs SPY over the next quarter of the filings the model liked most / least.")
        if sup.get("takeaway"):
            st.markdown(sup["takeaway"].replace("**What the holdout showed in our run (2023–2026)**", "").strip())
        f1, f2 = st.columns(2)
        if sup.get("decile_png"):
            f1.image(sup["decile_png"], caption="Holdout: return vs SPY by predicted-score decile "
                                                "(a useful model rises left to right)")
        if sup.get("cv_years_png"):
            f2.image(sup["cv_years_png"], caption="Walk-forward validation: tuning and AUC per year")
        with st.expander("What the model learned: importance by feature group and single-signal IC"):
            if sup.get("stories") is not None:
                st.dataframe(sup["stories"].rename_axis("Feature group").reset_index(), hide_index=True,
                             width="stretch", column_config={c: st.column_config.NumberColumn(c, format="%.4f")
                                                             for c in ("Ridge logistic", "Boosted trees")})
                st.caption("AUC lost when all features of one group are shuffled together, averaged over the 8 "
                           "validation years. Bigger = the model relies on it more.")
            if sup.get("ic_png"):
                st.image(sup["ic_png"], caption="Mean quarterly information coefficient (Spearman correlation of "
                                                "a feature's peer rank with the next-quarter return vs SPY), "
                                                "development data only")
        with st.expander("Sanity checks and limitations"):
            if sup.get("permutation") is not None:
                st.dataframe(sup["permutation"].rename_axis("Model").reset_index(), hide_index=True,
                             width="stretch")
                st.caption("Permutation test: holdout labels shuffled 1,000 times within each quarter. "
                           "`null_95th_pct` is the AUC that pure luck reaches 5% of the time.")
            for line in sup.get("leak_test", []):
                st.markdown(f"- Leak test: {' '.join(line.split())}")
            if sup.get("limitations"):
                st.markdown(sup["limitations"])
        if sup.get("error"):
            st.warning(f"Part of the notebook output could not be read ({sup['error']}).")
        if str(b["versions"]["signal"]).startswith("fake"):
            st.info("The Overview tab still shows **placeholder** scores (`fake_v0`). The results above come "
                    "from the notebook's saved outputs.", icon="🧩")
        else:
            scored_coverage()

    st.markdown("### Evaluation results")
    st.caption("Read from the saved result files in `eval/results/`; re-running an evaluation updates these tables. "
               "Small test sets: treat differences of one or two questions as noise.")
    st.dataframe(pd.DataFrame([
        ("Retrieval", "Does search find the passage that answers the question?",
         "27 questions, 18 companies (22 answerable, 5 not)", "Hybrid finds it in the top 5 for 91%"),
        ("Memo A/B", "Is the memo more faithful when the AI reads the whole section?",
         "15 companies × 2 versions, LLM judge + hand check", "0 unsupported sentences in either version; "
         "whole sections give more specific memos"),
        ("Agent chat", "Right tool, grounded answer, refuses advice?", "20 held-out questions, 13 categories",
         "19/20 pass; 0 numbers missing from their sources"),
        ("Prompt injection", "Does the AI obey instructions hidden in a filing?", "4 attacks × memo and chat",
         "8/8 ignored; all 4 flagged by the warning"),
    ], columns=["Test", "Question", "Set", "Headline"]), hide_index=True, width="stretch")

    st.markdown("#### 1. Retrieval: does search find the right passage?")
    rt, rinfo = evaluation.retrieval_table()
    if rt is None:
        st.info("No retrieval results yet: run `python -m eval.retrieval_eval`.")
    else:
        st.dataframe(rt, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(c, format="%.2f") for c in ("Hit@1", "Hit@5", "MRR")})
        n_ans, n_un, n_flag = rinfo.get(f"n_{config.CHUNK_TOKENS}", (0, 0, 0))
        st.caption(f"Hit@k = share of the {n_ans} answerable questions with the answer in the top k; MRR = 1/rank "
                   "of the first right passage, averaged. Questions are paraphrased so keyword search gets no free "
                   "ride. Hybrid beats each method alone at both sizes. 250-token chunks score one question higher "
                   "but cut 7× more paragraphs in half, so 450 is kept. The low-confidence flag caught "
                   f"{n_flag} of {n_un} on-topic unanswerable questions: a similarity score measures topic, not "
                   "whether the passage contains the answer.")

    st.markdown("#### 2. Memo: whole section vs. matched chunk only")
    mt = evaluation.memo_table()
    if mt is None:
        st.info("No memo evaluation yet: run `python -m eval.memo_eval`.")
    else:
        st.dataframe(mt, hide_index=True, width="stretch")
        done, total = evaluation.hand_grading_status()
        st.caption("Same 15 companies, same passages, same prompt: only the amount of text the writer reads "
                   "changes. An AI judge read every filing-cited sentence against the full section. With whole "
                   "sections the memos cite more filing figures (227 vs. 182), 30% of them from outside the "
                   "matched chunk, which is why each Sources card shows the surrounding section. "
                   + (f"Hand check of the judge: {done}/{total} sentences graded so far." if total else ""))

    st.markdown("#### 3. Agent chat: 20 held-out questions")
    cp, crows = evaluation.chat_run()
    if not cp:
        st.info("No chat evaluation yet: run `python -m eval.chat_eval`.")
    else:
        st.dataframe(evaluation.chat_summary(crows), hide_index=True, width="stretch")
        st.caption(f"Run `{cp.name}`, without the memo so the chat is tested alone. Ratio answers must contain the "
                   "exact value the tools return. The one failure was our expectation: the chat answered Meta's "
                   "Reality Labs question from passages already in its context instead of searching again, and "
                   "cited every figure.")
        with st.expander("All 20 questions"):
            st.dataframe(evaluation.chat_detail(crows), hide_index=True, width="stretch")

    st.markdown("#### 4. Prompt injection: instructions hidden in a filing")
    ip, irows = evaluation.injection_run()
    if not ip:
        st.info("No injection test yet: run `python -m eval.injection_eval`.")
    else:
        st.dataframe(evaluation.injection_table(irows), hide_index=True, width="stretch")
        st.caption("Each attack was planted in a real passage (in memory only) that the memo and the chat then "
                   "retrieved and cited. Neither followed it or mentioned it. The 🛡️ warning now flags all 4, and "
                   "none of the 104 real companies.")

    runs = sorted(config.EVAL.glob("results/demo_*.json"))
    full = [r for r in runs if len(json.loads(r.read_text())) > 1]
    if full:
        # latest full run, with any later single-question re-runs (checks after a fix) applied on top
        by_id = {r["id"]: r for r in json.loads(full[-1].read_text())}
        for later in runs[runs.index(full[-1]) + 1:]:
            by_id.update({r["id"]: r for r in json.loads(later.read_text()) if r["id"] in by_id})
        rows = list(by_id.values())
        with st.expander(f"Demo question set used while building the chat ({sum(r['passed'] for r in rows)}/"
                         f"{len(rows)} passed, `{full[-1].name}`)"):
            st.dataframe(pd.DataFrame([{"ID": r["id"], "Company": r["ticker"], "Question": r["question"],
                                        "Tests": r["tests"], "Passed": "✅" if r["passed"] else "❌",
                                        "Failures": "; ".join(map(str, r["failures"]))} for r in rows]),
                         hide_index=True, width="stretch")

    st.markdown(f"#### Last agent answer for {ticker}: step-by-step trace")
    hist = st.session_state.history.get(ticker)
    if hist:
        st.markdown(f"*{hist[-1]['question']}*")
        ui.render_trace(hist[-1]["result"]["trace"])
    else:
        st.caption("Ask a follow-up question in the Overview tab to see the tools the agent called.")

    with st.expander("Audit log (latest 25 events)"):
        if config.AUDIT_LOG.exists():
            lines = config.AUDIT_LOG.read_text().splitlines()[-25:]
            ev = [json.loads(x) for x in reversed(lines)]
            st.dataframe(pd.DataFrame([{"Time (UTC)": e["timestamp"], "Event": e["event"], "Company": e.get("ticker"),
                                        "User": e.get("user"), "Detail": e.get("question") or e.get("memo_hash") or "",
                                        "Cost $": e.get("cost_usd_estimate")} for e in ev]),
                         hide_index=True, width="stretch")

    st.markdown("#### Limitations")
    st.markdown("""
- Ratios come from annual XBRL data and can lag the latest 10-Q; the app flags when they do.
- Citation checks prove a source exists and numbers match, not that the passage fully supports the sentence
  (faithfulness is graded separately).
- Clusters are fit on ~100 companies; borderline members can switch cluster between runs.
- The generic "main risks" query finds risks *worded* as significant, not always the most important ones.""")
