"""News-sentiment test: news (Tavily or Massive) -> FinBERT -> average sentiment per period.

Run from the project root:
    .venv-rag/bin/python experiments/news_sentiment/run.py                 # default tickers
    .venv-rag/bin/python experiments/news_sentiment/run.py --tickers AAPL  # one ticker
    .venv-rag/bin/python experiments/news_sentiment/run.py --source massive
    .venv-rag/bin/python experiments/news_sentiment/run.py --source combined   # Massive + Tavily fallback + publisher cap
    .venv-rag/bin/python experiments/news_sentiment/run.py --check-labels  # after hand-labelling

Cost: about 26 Tavily credits per ticker for 6 months (one 1-credit call per week).
Massive: one request per ticker (more if it pages past 1,000 articles).
Results are cached in data/cache/news*/, so a re-run on the same day is free.
Outputs go to results/<source>/.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import combine  # noqa: E402
import fetch_massive  # noqa: E402
import fetch_news  # noqa: E402
from fetch_news import ROOT, clean  # noqa: E402
from score import score_articles  # noqa: E402

RESULTS = HERE / "results"
FETCHERS = {"tavily": fetch_news.fetch_company, "massive": fetch_massive.fetch_company}
DEFAULT_TICKERS = ["AAPL", "NVDA", "INTC", "WOLF", "LAZR"]
HORIZONS = {"1W": 7, "1M": 30, "3M": 91, "6M": 182}
VARIANTS = ("title", "snippet", "full")
MIN_ARTICLES = 10  # fewer articles than this in a period -> flagged as low coverage
MAIN = "snippet"   # variant used for the headline numbers and the chart


def company_name(ticker: str) -> str:
    u = pd.read_csv(ROOT / "data" / "shared" / "universe.csv")
    row = u[u.ticker == ticker]
    return row["name"].iloc[0] if len(row) else ticker


def summarise(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    rows = []
    for t, g in df.groupby("ticker", sort=False):
        for h, days in HORIZONS.items():
            w = g[g.published >= now - timedelta(days=days)]
            n = len(w)
            row = {"ticker": t, "horizon": h, "n_articles": n,
                   "low_coverage": n < MIN_ARTICLES}
            if n:
                lab = w[f"{MAIN}_label"].value_counts(normalize=True)
                row.update({
                    "mean_score": w[f"{MAIN}_score"].mean(),
                    "median_score": w[f"{MAIN}_score"].median(),
                    "pct_pos": lab.get("positive", 0.0),
                    "pct_neg": lab.get("negative", 0.0),
                    "pct_neu": lab.get("neutral", 0.0),
                    # % positive articles minus % negative articles
                    "net_share": lab.get("positive", 0.0) - lab.get("negative", 0.0),
                })
                for v in VARIANTS:
                    if v != MAIN:
                        row[f"mean_{v}"] = w[f"{v}_score"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(week=df.published.dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time)
    return (d.groupby(["ticker", "week"])
             .agg(n=(f"{MAIN}_score", "size"), mean_score=(f"{MAIN}_score", "mean"))
             .reset_index())


def chart(wk: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tickers = list(dict.fromkeys(wk.ticker))
    fig, axes = plt.subplots(len(tickers), 1, figsize=(9, 1.9 * len(tickers) + 0.6),
                             sharex=True, squeeze=False)
    for ax, t in zip(axes[:, 0], tickers):
        g = wk[wk.ticker == t].set_index("week")
        # reindex on every week so weeks with no articles show as gaps, not joined lines
        full = pd.date_range(wk.week.min(), wk.week.max(), freq="7D")
        g = g.reindex(full).rename_axis("week").reset_index()
        ax.axhline(0, color="#bdbdbd", lw=1)
        ax.plot(g.week, g.mean_score, color="#257de0", lw=2, marker="o", ms=4)
        ax.set_ylim(-1, 1)
        ax.set_yticks([-1, 0, 1])
        ax.set_title(f"{t}  ·  {int(g.n.sum())} articles", loc="left", fontsize=10, color="#191919")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bdbdbd")
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors="#666666", labelsize=8)
    fig.suptitle("Weekly mean FinBERT news sentiment (P(pos) − P(neg))", x=0.01, ha="left",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def label_sample(df: pd.DataFrame, path: Path, n: int = 30) -> None:
    if path.exists() and pd.read_csv(path)["my_label"].notna().any():
        print(f"  {path.name} already has your labels; not overwritten")
        return
    s = df.sample(min(n, len(df)), random_state=0)
    s = s[["ticker", "published", "title", "title_label", f"{MAIN}_label"]].assign(my_label="")
    s.to_csv(path, index=False)


def check_labels(path: Path) -> None:
    s = pd.read_csv(path).dropna(subset=["my_label"])
    s["my_label"] = s.my_label.str.strip().str.lower()
    if s.empty:
        raise SystemExit(f"Fill the my_label column of {path} (positive/negative/neutral) first")
    for col in ("title_label", f"{MAIN}_label"):
        acc = (s[col] == s.my_label).mean()
        print(f"\n{col}: agrees with your labels on {acc:.0%} of {len(s)} headlines")
        print(pd.crosstab(s.my_label, s[col], rownames=["you"], colnames=["finbert"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--source", choices=[*FETCHERS, "combined"], default="combined")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and re-query the source")
    ap.add_argument("--check-labels", action="store_true")
    a = ap.parse_args()
    OUT = RESULTS / a.source
    OUT.mkdir(parents=True, exist_ok=True)

    if a.check_labels:
        check_labels(OUT / "label_sample.csv")
        return

    now = datetime.now(timezone.utc)
    all_articles, total_credits = [], 0
    for t in a.tickers:
        name = company_name(t)
        if a.source == "combined":
            kept, r = combine.fetch_company(t, name, a.months, a.refresh)
            total_credits += r["tavily_credits"]
            print(f"{t} ({name}): Massive {r['massive_kept']} relevant; Tavily used for "
                  f"{r['tavily_weeks']}/26 thin weeks ({r['tavily_credits']} credits); "
                  f"merged {r['merged']} -> {r['after_cap']} after publisher cap "
                  f"({r['from_massive']} Massive, {r['from_tavily']} Tavily); "
                  f"top publisher {r['top_publisher']} {r['top_share']:.0%}")
            all_articles += kept
            continue
        arts, credits = FETCHERS[a.source](t, name, a.months, a.refresh)
        kept, st = clean(arts, t, name)
        total_credits += credits
        print(f"{t} ({name}): {st['raw']} results -> {st['kept']} kept "
              f"(dups {st['dup']}, off-topic {st['off_topic']}, undated {st['no_date']}); "
              f"{credits} {'credits spent' if a.source == 'tavily' else 'API requests'}")
        all_articles += kept
    if not all_articles:
        raise SystemExit("No articles kept.")

    print(f"Scoring {len(all_articles)} articles with FinBERT ({', '.join(VARIANTS)}) ...")
    score_articles(all_articles, VARIANTS)

    df = pd.DataFrame(all_articles)
    df["published"] = pd.to_datetime(df.published, utc=True)
    df.drop(columns=["raw_content"]).to_csv(OUT / "articles.csv", index=False)

    summ = summarise(df, now)
    summ.to_csv(OUT / "summary.csv", index=False)
    wk = weekly(df)
    wk.to_csv(OUT / "weekly.csv", index=False)
    chart(wk, OUT / "weekly_sentiment.png")
    label_sample(df, OUT / "label_sample.csv")

    agree = {f"{x} vs {y}": (df[f"{x}_label"] == df[f"{y}_label"]).mean()
             for x, y in [("title", "snippet"), ("snippet", "full"), ("title", "full")]}

    pd.set_option("display.width", 160)
    print(f"\n{a.source}: {total_credits} {'API requests' if a.source == 'massive' else 'Tavily credits spent'} this run")
    if "massive_sentiment" in df and a.source == "massive":
        m = df.dropna(subset=["massive_sentiment"])
        print(f"FinBERT ({MAIN}) agrees with Massive's own sentiment on "
              f"{(m[f'{MAIN}_label'] == m.massive_sentiment).mean():.0%} of {len(m)} articles")
        print(pd.crosstab(m.massive_sentiment, m[f"{MAIN}_label"], rownames=["massive"], colnames=["finbert"]))
    print(f"\nSummary (main variant = {MAIN}; score = P(pos) - P(neg), -1..+1):")
    print(summ.round(3).to_string(index=False))
    print("\nLabel agreement between text variants:",
          ", ".join(f"{k} {v:.0%}" for k, v in agree.items()))
    print(f"\nWrote {OUT.relative_to(ROOT)}/: articles.csv, summary.csv, weekly.csv, "
          "weekly_sentiment.png, label_sample.csv")


if __name__ == "__main__":
    main()
