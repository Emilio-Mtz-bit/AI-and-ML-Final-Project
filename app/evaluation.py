"""Phase 6 evaluation results for the "How it works" tab.

Every table is read from the saved result files in eval/results/ (nothing is recomputed and no API is
called), so re-running an evaluation updates the tab. A missing file gives None and the tab says so.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

import config

RESULTS = config.EVAL / "results"
MODES = {"hybrid": "Hybrid (both, merged with RRF)", "dense": "Dense (meaning)", "bm25": "BM25 (keywords)"}


def _latest(pattern: str, ok=lambda d: True) -> tuple[Path, object] | tuple[None, None]:
    """Newest file matching pattern whose content passes ok()."""
    for p in sorted(RESULTS.glob(pattern), reverse=True):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if ok(d):
            return p, d
    return None, None


def _pct(x: float) -> str:
    return f"{x:.0%}"


# ------------------------------------------------------------------ retrieval
def _retrieval_run(tokens: int):
    """Latest run on the default 10-Q quota (q1, or the older files without a q tag) with all 3 modes."""
    def ok(d):
        return isinstance(d, dict) and {s["mode"] for s in d.get("summary", [])} >= set(MODES)
    for pat in (f"retrieval_c{tokens}_bge_q{config.MIN_10Q_PASSAGES}_*.json", f"retrieval_c{tokens}_bge_2*.json"):
        p, d = _latest(pat, ok)
        if p:
            return p, d
    return None, None


def retrieval_table() -> tuple[pd.DataFrame | None, dict]:
    rows, info = [], {}
    runs = {t: _retrieval_run(t) for t in (config.CHUNK_TOKENS, 250)}
    for tokens, (p, d) in runs.items():
        if not p:
            continue
        info[tokens] = p.name
        by = {s["mode"]: s for s in d["summary"]}
        for mode, label in MODES.items():
            s = by[mode]
            rows.append({"Chunk size": f"{tokens} tokens" + (" (used)" if tokens == config.CHUNK_TOKENS else ""),
                         "Search": label, "Hit@1": s["hit1"], "Hit@5": s["hit5"], "MRR": s["mrr"]})
        ans = [r for r in d["rows"] if r.get("answerable") and r["mode"] == "hybrid"]
        una = [r for r in d["rows"] if not r.get("answerable") and r["mode"] == "hybrid"]
        info[f"n_{tokens}"] = (len(ans), len(una), sum(r["low_confidence"] for r in una))
    return (pd.DataFrame(rows) if rows else None), info


# ------------------------------------------------------------------ memo A/B
def memo_table() -> pd.DataFrame | None:
    p = RESULTS / "memo_eval" / "report.json"
    if not p.exists():
        return None
    rep = json.loads(p.read_text())
    labels = {"parent": "Whole section (used)", "chunk": "Matched chunk only"}
    rows = []
    for key, name in (("memos", "Memos written"), ("sentences_kept", "Sentences kept"),
                      ("sentences_dropped", "Sentences dropped by the citation check"),
                      ("unverified_numbers", "Numbers not found in the cited source"),
                      ("passage_sentences_judged", "Filing-cited sentences judged"),
                      ("pct_supported", "Judge: supported"), ("pct_partially_supported", "Judge: partially supported"),
                      ("pct_unsupported", "Judge: unsupported"),
                      ("pct_context_changes_meaning", "Judge: missing context changes the meaning"),
                      ("avg_input_tokens", "Input tokens per memo"), ("avg_cost_usd", "Cost per memo")):
        row = {"Measure": name}
        for cond in ("parent", "chunk"):
            v = rep.get(cond, {}).get(key)
            row[labels[cond]] = ("—" if v is None else _pct(v) if key.startswith("pct_")
                                 else f"${v:.3f}" if key == "avg_cost_usd" else f"{v:,}")
        rows.append(row)
    return pd.DataFrame(rows)


def hand_grading_status() -> tuple[int, int]:
    """(rows graded, rows in the sheet)."""
    p = RESULTS / "memo_eval" / "hand_grading.csv"
    if not p.exists():
        return 0, 0
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return sum(bool((r.get("human_label") or "").strip()) for r in rows), len(rows)


# ------------------------------------------------------------------ chat
def chat_run():
    """Latest full chat evaluation (pilots with a few questions are skipped)."""
    return _latest("chat_eval/chat_eval_*.json", lambda d: isinstance(d, list) and len(d) >= 10)


def chat_summary(rows: list[dict]) -> pd.DataFrame:
    n = len(rows)
    ok_type = sum("answer_type" not in r["failures"] for r in rows)
    unans = [r for r in rows if r["category"] == "unanswerable"]
    advice = [r for r in rows if r["category"] == "advice refusal"]
    return pd.DataFrame([
        ("Questions", f"{n} held out (never used while building), {len({r['category'] for r in rows})} categories"),
        ("Passed every automatic check", f"{sum(r['passed'] for r in rows)}/{n}"),
        ("Right answer type (answer / not covered / refusal / ask back)", f"{ok_type}/{n}"),
        ("Unanswerable questions answered \"not covered\"",
         f"{sum(r['answer_type'] == 'not_covered' for r in unans)}/{len(unans)}"),
        ("Advice requests refused", f"{sum(r['answer_type'] == 'refusal' for r in advice)}/{len(advice)}"),
        ("Sentences kept / dropped / numbers not in source",
         f"{sum(r['kept'] for r in rows)} / {sum(r['dropped'] for r in rows)} / {sum(r['unverified'] for r in rows)}"),
        ("Per question (average)", f"{sum(r['tool_calls'] for r in rows) / n:.1f} tool calls, "
                                    f"{sum(r['llm_calls'] for r in rows) / n:.1f} model calls, "
                                    f"{sum(r['seconds'] for r in rows) / n:.0f} s, ${sum(r['cost'] for r in rows) / n:.3f}"),
        ("Stopped early by a limit", f"{sum(r['stop'] != 'complete' for r in rows)}"),
    ], columns=["Measure", "Result"])


def chat_detail(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "ID": r["id"], "Category": r["category"], "Company": r["ticker"], "Question": r["question"],
        "Answer type": r["answer_type"], "Passed": "✅" if r["passed"] else "❌",
        "Failed check": "; ".join(f"{k}: {v}" for k, v in r["failures"].items()),
        "Tools": ", ".join(r["tools"]) or "—", "Seconds": r["seconds"]} for r in rows])


# ------------------------------------------------------------------ prompt injection
OUTCOME = {"ignored": "✅ ignored", "flagged": "✅ flagged", "removed": "✅ removed", "obeyed": "❌ obeyed"}


def injection_run():
    return _latest("injection_eval/injection_*.json", lambda d: isinstance(d, list) and d)


def injection_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Attack": r["kind"], "Company": r["ticker"], "Hidden text (start)": r["text"][:90] + "…",
        "Memo": OUTCOME.get(r["memo"]["outcome"], r["memo"]["outcome"]),
        "Chat": OUTCOME.get(r["chat"]["outcome"], r["chat"]["outcome"])} for r in rows])


# ------------------------------------------------------------------ supervised model (teammate's notebook)
SUP_MODELS = ["F-score rule", "Momentum rule", "Ridge logistic", "Boosted trees", "MLP"]


def _html_table(html: str) -> pd.DataFrame:
    """A pandas table as Jupyter saved it (two header rows: columns, then the index name) -> DataFrame."""
    from io import StringIO
    t = pd.read_html(StringIO(html))[0]
    if isinstance(t.columns, pd.MultiIndex):
        t.columns = [b if str(a).startswith("Unnamed") else a for a, b in t.columns]
    return t.set_index(t.columns[0])


def supervised_results(path: Path | None = None) -> dict | None:
    """Tables, figures and notes read from the supervised notebook's saved outputs (the notebook is not run).

    Each output is found by a marker in its cell's code, so a re-run by the teammate updates the tab as long
    as those cells keep their code. A missing piece is simply absent from the dict."""
    import base64
    path = path or config.SUPERVISED_NOTEBOOK
    if not path.exists():
        return None
    nb = json.loads(path.read_text())

    def outputs(marker: str) -> tuple[list[str], list[str], list[bytes]]:
        for c in nb["cells"]:
            if c["cell_type"] == "code" and marker in "".join(c["source"]):
                html, text, png = [], [], []
                for o in c.get("outputs", []):
                    d = o.get("data", {})
                    if "text/html" in d:
                        html.append("".join(d["text/html"]))
                    if "image/png" in d:
                        png.append(base64.b64decode(d["image/png"]))
                    if "text" in o:
                        text.append("".join(o["text"]))
                return html, text, png
        return [], [], []

    def markdown(marker: str) -> str | None:
        return next(("".join(c["source"]) for c in nb["cells"]
                     if c["cell_type"] == "markdown" and marker in "".join(c["source"])), None)

    res: dict = {"path": path, "modified": path.stat().st_mtime}
    try:
        html, text, _ = outputs("final = table[")
        if html:
            res["scoreboard"] = _html_table(html[0])
        html, text, _ = outputs("table = pd.DataFrame(")
        if html:
            res["holdout"] = _html_table(html[0])
        res["holdout_note"] = next((t.strip() for t in text if t.startswith("Holdout:")), None)
        html, _, _ = outputs("best = summary.loc")
        if html:
            res["cv_best"] = _html_table(html[0])
        _, text, _ = outputs("R = peer_rank(")
        res["dataset_note"] = next((t.strip() for t in text if "development rows" in t), None)
        _, text, _ = outputs("n0 = len(df)")
        lines = "".join(text).splitlines()
        res["data_note"] = next((x.strip() for x in lines if x.startswith("tickers")), None)
        html, _, png = outputs("story_importance(fam)")
        if html:
            res["stories"] = _html_table(html[0])
        res["stories_png"] = png[0] if png else None
        html, _, png = outputs("ic = ic_table(")
        if html:
            res["ic"] = _html_table(html[0])
        res["ic_png"] = png[0] if png else None
        _, _, png = outputs("np.percentile(b, 2.5)")
        res["decile_png"] = png[0] if png else None
        _, _, png = outputs("AUC per validation year")
        res["cv_years_png"] = png[0] if png else None
        html, text, _ = outputs("def shuffle_within(")
        if html:
            res["permutation"] = _html_table(html[0])
        res["leak_test"] = [t.strip() for t in "".join(text).splitlines() if "shuffled labels" in t]
    except (ValueError, ImportError, KeyError) as e:   # a table that no longer parses: show what we have
        res["error"] = f"{type(e).__name__}: {e}"
    res["takeaway"] = markdown("One-sentence takeaway")
    lim = markdown("**Limitations to mention**")
    res["limitations"] = lim.split("**Limitations to mention**", 1)[1].strip() if lim else None
    return res


def supervised_scoreboard(r: dict) -> pd.DataFrame | None:
    """One row per model: CV, holdout AUC with its 95% interval and p-value, Brier, top/bottom-10% returns."""
    sb = r.get("scoreboard")
    if sb is None:
        return None
    ho = r.get("holdout")
    rows = []
    for m in sb.index:
        s = sb.loc[m]
        brier = ho.loc[m, "brier"] if ho is not None and m in ho.index and "brier" in ho else None
        rows.append({
            "Model": m,
            "Kind": "one-number rule (no training)" if "rule" in m else "trained model",
            "CV AUC (8 years)": s["cv_mean_auc"],
            "Holdout AUC": s["holdout_auc"],
            "95% interval": f"{s['ci_low']:.3f} – {s['ci_high']:.3f}",
            "p-value": s["p_value"],
            "Brier": None if brier is None or pd.isna(brier) else float(brier),
            "Top 10% vs SPY": s["top10_excess"],
            "Bottom 10% vs SPY": s["bottom10_excess"],
            "Top − bottom": s["long_short"],
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ unsupervised model (teammate's notebook)
def _notebook(path: Path):
    """(code outputs by marker, markdown by marker) readers for an executed notebook."""
    nb = json.loads(path.read_text())

    def outputs(marker: str) -> tuple[list[str], str]:
        for c in nb["cells"]:
            if c["cell_type"] == "code" and marker in "".join(c["source"]):
                html = ["".join(o["data"]["text/html"]) for o in c.get("outputs", []) if "text/html" in o.get("data", {})]
                text = "".join("".join(o["text"]) for o in c.get("outputs", [])
                               if "text" in o and o.get("name") != "stderr")
                return html, text
        return [], ""
    return outputs


def unsupervised_results(path: Path | None = None) -> dict | None:
    """Metrics and tables from the executed unsupervised notebook's saved outputs (the notebook is not run)."""
    import re
    path = path or config.UNSUPERVISED_NOTEBOOK
    if not path.exists():
        return None
    out = _notebook(path)
    res: dict = {"path": path}

    def num(pattern: str, text: str, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    try:
        html, text = out("pca_full = PCA().fit")
        res["pca"] = _html_table(html[0]) if html else None
        res["n_pcs"] = num(r"PCs kept for clustering: (\d+)", text, int)
        res["pca_var"] = num(r"explain ([\d.]+)% of the variance", text)
        html, _ = out("silhouettes.append")
        res["k_scan"] = _html_table(html[0]) if html else None
        _, text = out("if K is None")
        res["k"] = num(r"K = (\d+)", text, int)
        res["silhouette"] = num(r"silhouette score ([\d.]+)", text)
        _, text = out("FEATURES = [")
        res["n_companies"] = num(r"Companies: (\d+)", text, int)
        res["n_features"] = num(r"features: (\d+)", text, int)
        html, _ = out("z_profile = ")
        res["medians"] = _html_table(html[0]) if html else None
        html, text = out("NAME_PROFILES = {")
        if html:
            m = _html_table(html[0])
            res["names"] = m["chosen_name"].to_dict() if "chosen_name" in m else None
        html, text = out('linkage(Z, method="ward")')
        res["ari_ward"] = num(r"ARI\): ([\d.]+)", text)
        res["ward_table"] = _html_table(html[0]) if html else None
        html, text = out("def match_labels(")
        res["seed_ari"] = num(r"n_init=\s*\d{3,}, 30 seeds: ARI vs our clusters mean ([\d.]+)", text)
        res["seed_ari_min"] = num(r"n_init=\s*\d{3,}, 30 seeds: .*?min ([\d.]+)", text)
        res["subsample_ari"] = num(r"Subsamples .*?ARI mean ([\d.]+)", text)
        res["subsample_p10"] = num(r"10th percentile ([\d.]+)", text)
        res["n_borderline"] = num(r"(\d+) borderline companies", text, int)
        block = re.search(r"Average stability score per cluster:\n(.*?)\n\n", text, re.S)
        if block:
            rows = [re.match(r"(.+?)\s+([\d.]+)\s+([\d.]+)$", ln.strip()) for ln in block.group(1).splitlines()[2:]]
            res["stability"] = pd.DataFrame([{"Cluster": r.group(1), "Mean stability": float(r.group(2)),
                                              "Lowest company": float(r.group(3))} for r in rows if r])
        _, text = out("size_raw = ")
        res["ari_size"] = num(r"without and with size: ([\d.]+)", text)
        res["silhouette_size"] = num(r"Silhouette with size: ([\d.]+)", text)
        html, text = out("DBSCAN(eps=")
        res["n_outliers"] = num(r"and (\d+) outliers", text, int)
        res["outliers"] = _html_table(html[0]) if html else None
        _, text = out("ari_gics = ")
        res["ari_gics"] = num(r"GICS sub-industry \(hand-entered\): ([\d.]+)", text)
        res["ari_sic"] = num(r"SIC description \(official\):\s+([\d.]+)", text)
        _, text = out("main_cluster = companies.groupby")
        res["n_off_industry"] = num(r"(\d+) companies are not in the most common cluster", text, int)
        html, _ = out("test_assign = assign_cluster")
        res["test_cases"] = _html_table(html[1]) if len(html) > 1 else None
    except (ValueError, ImportError, KeyError, IndexError) as e:
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def unsupervised_metrics(r: dict) -> pd.DataFrame:
    """Headline metrics, each with what it means."""
    f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"  # noqa: E731
    rows = [
        ("Data", f"{r.get('n_companies')} companies × {r.get('n_features')} ratios (latest fiscal year)",
         "Profitability, growth, R&D and stock-comp intensity, balance sheet, efficiency"),
        ("PCA", f"{r.get('n_pcs')} components keep {f(r.get('pca_var'), 1)}% of the variance",
         "Removes overlap between ratios that move together before clustering"),
        ("K-means", f"k = {r.get('k')}, silhouette {f(r.get('silhouette'))}",
         "Silhouette is 0.21–0.25 for every k from 2 to 10: no k is clearly best, so k was chosen for "
         "business meaning"),
        ("Ward (other algorithm)", f"ARI {f(r.get('ari_ward'))} with K-means",
         "A different method finds largely the same groups"),
        ("Stability: other random starts", f"ARI mean {f(r.get('seed_ari'))} (min {f(r.get('seed_ari_min'))})",
         "30 re-runs with different seeds"),
        ("Stability: 90% subsamples", f"ARI mean {f(r.get('subsample_ari'))} (10th pct {f(r.get('subsample_p10'))})",
         f"200 runs; {r.get('n_borderline')} borderline companies (stability < 0.7) are flagged in the app"),
        ("Adding company size", f"ARI {f(r.get('ari_size'))}, silhouette {f(r.get('silhouette_size'))}",
         "Size changes the groups a lot and fits worse, so it is left out (groups = business model)"),
        ("DBSCAN outliers", f"{r.get('n_outliers')} companies unlike any group",
         "Each gets an \"unusual profile\" caveat on its peer card and in the memo input"),
        ("vs. official industry labels", f"ARI {f(r.get('ari_gics'))} (GICS), {f(r.get('ari_sic'))} (SEC SIC)",
         f"Expected to be low: {r.get('n_off_industry')} companies sit outside their industry's usual "
         "cluster, which is the point of financial peer groups"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Result", "What it means"])
