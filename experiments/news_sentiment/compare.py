"""Compare the two news sources on the same tickers (run after run.py for both).

    .venv-rag/bin/python experiments/news_sentiment/compare.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent / "results"
SOURCES = tuple(s for s in ("tavily", "massive", "combined") if (RES / s / "summary.csv").exists())


def load(src: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = RES / src
    arts = pd.read_csv(d / "articles.csv", parse_dates=["published"])
    return arts, pd.read_csv(d / "summary.csv"), pd.read_csv(d / "weekly.csv")


def main() -> None:
    data = {s: load(s) for s in SOURCES}
    pd.set_option("display.width", 180)

    # 1. Coverage: how many articles, and how evenly spread over the 26 weeks
    rows = []
    for s, (arts, _, wk) in data.items():
        for t, g in arts.groupby("ticker"):
            w = wk[wk.ticker == t]
            rows.append({"ticker": t, "source": s, "articles": len(g),
                         "weeks_with_any": len(w), "weeks_with_5+": int((w.n >= 5).sum()),
                         "median_per_week": w.n.median()})
    print("Coverage over 6 months (26 weeks):")
    print(pd.DataFrame(rows).pivot(index="ticker", columns="source").round(1).to_string())

    # 2. Sentiment per horizon side by side
    cols = ["ticker", "horizon", "n_articles", "mean_score", "net_share"]
    m = None
    for s in SOURCES:
        x = data[s][1][cols].rename(columns={c: f"{c}_{s[:3]}" for c in cols[2:]})
        m = x if m is None else m.merge(x, on=["ticker", "horizon"])
    print("\nSentiment by period (score = P(pos) - P(neg); net_share = %pos - %neg):")
    print(m.round(3).to_string(index=False))

    # 3. Do the two sources find the same articles?
    ta, ma = data["tavily"][0], data["massive"][0]
    norm = lambda u: u.str.replace(r"[?#].*$", "", regex=True).str.rstrip("/").str.lower()
    overlap = len(set(norm(ta.url)) & set(norm(ma.url)))
    print(f"\nSame article URL in both sources: {overlap} "
          f"(of {len(ta)} Tavily and {len(ma)} Massive articles)")

    # 4. Where Massive's articles come from
    if "publisher" in ma:
        print("\nTop Massive publishers:")
        print(ma.publisher.value_counts().head(8).to_string())

    # 5. Combined source: where its articles come from, and the biggest publisher share
    if "combined" in data:
        ca = data["combined"][0]
        mix = ca.groupby("ticker").agg(articles=("url", "size"),
                                       from_tavily=("source", lambda x: (x == "tavily").mean()),
                                       top_publisher_share=("publisher_domain",
                                                            lambda x: x.value_counts(normalize=True).iloc[0]))
        print("\nCombined source mix (share of articles):")
        print(mix.round(2).to_string())


if __name__ == "__main__":
    main()
