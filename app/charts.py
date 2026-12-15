"""Plotly figures for the app. Colors follow one fixed palette (validated categorical order, status colors
kept separate), thin marks, recessive grid, hover on every mark.

Teammates' chart functions (plot_confusion_matrix, ...) can be added here or imported, as long as they
return a Plotly figure: the app only calls st.plotly_chart(fig).
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------- palette
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (scatter-safe as a set)
CONTEXT = "#c9ced6"                                     # everything that is not in focus
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}


def _layout(fig: go.Figure, height: int = 420, **kw) -> go.Figure:
    base = dict(
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13, color=INK),
        margin=dict(l=10, r=10, t=30, b=10),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=INK_2), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_layout(**{**base, **kw})
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=INK_2),
                title_font=dict(color=INK_2, size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


# ---------------------------------------------------------------- peer map (focus + context)
def peer_map(clusters: pd.DataFrame, names: pd.Series, ticker: str, nearest: list[str]) -> go.Figure:
    """PCA map of the universe. Only the selected company, its nearest peers and its own cluster get color;
    the other clusters stay gray, so the chart never needs more than 3 hues."""
    df = clusters.reset_index().copy()
    df["name"] = df["ticker"].map(names)
    label = df.loc[df.ticker == ticker, "cluster_label"].iat[0]
    df["group"] = "Other clusters"
    df.loc[df.cluster_label == label, "group"] = f"Same cluster: {label}"
    df.loc[df.ticker.isin(nearest), "group"] = "Nearest peers"
    df.loc[df.ticker == ticker, "group"] = "Selected"

    styles = [  # drawn back to front
        ("Other clusters", CONTEXT, 8, None),
        (f"Same cluster: {label}", BLUE, 9, None),
        ("Nearest peers", ORANGE, 10, "top center"),
        ("Selected", INK, 15, "bottom center"),
    ]
    fig = go.Figure()
    for group, color, size, textpos in styles:
        d = df[df.group == group]
        if d.empty:
            continue
        stab = d.cluster_stability.map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")
        if group == "Nearest peers":     # alternate label sides (sorted by height) so close points stay legible
            d = d.sort_values("pc2")
            textpos = [("bottom ", "top ")[i % 2] + ("left", "right")[(i // 2) % 2] for i in range(len(d))]
            stab = d.cluster_stability.map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")
        fig.add_trace(go.Scatter(
            x=d.pc1, y=d.pc2, mode="markers+text" if textpos else "markers", name=group,
            text=d.ticker if textpos else None, textposition=textpos,
            textfont=dict(color=INK, size=12 if group == "Selected" else 11),
            marker=dict(color=color, size=size, line=dict(color=SURFACE, width=2),
                        symbol="diamond" if group == "Selected" else "circle"),
            customdata=list(zip(d.name, d.ticker, d.cluster_label, stab)),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{customdata[2]}"
                          "<br>Cluster stability %{customdata[3]}<extra></extra>",
        ))
    fig.update_xaxes(title_text="PC1", zeroline=False)
    fig.update_yaxes(title_text="PC2", zeroline=False)
    return _layout(fig, height=520)


# ---------------------------------------------------------------- one ratio over time, 2+ companies
def ratio_trend(cmp: dict, reference: float | None = None, reference_label: str = "") -> go.Figure:
    """Lines for compare_companies() output. At most 3 companies (slots 1-3)."""
    pct = cmp["unit"] == "pct"
    fig = go.Figure()
    for color, row in zip((BLUE, ORANGE, AQUA), cmp["companies"]):
        pts = [v for v in row["values"] if v["value"] is not None]
        if not pts:
            continue
        x = [f"FY{v['fiscal_year']}" for v in pts]      # aligned by fiscal year; year-ends differ
        y = [v["value"] for v in pts]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=row["ticker"], customdata=[v["fiscal_year_end"] for v in pts],
            line=dict(color=color, width=2), marker=dict(color=color, size=8, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{row['ticker']}</b> %{{x}} (ends %{{customdata}})<br>{cmp['metric_name']}: "
                          + ("%{y:.1%}" if pct else "%{y:.2f}x") + "<extra></extra>",
        ))
        fig.add_annotation(x=x[-1], y=y[-1], text=f"<b>{row['ticker']}</b>", showarrow=False,
                           xanchor="left", xshift=10, font=dict(color=INK, size=12))
    if reference is not None:
        fig.add_hline(y=reference, line=dict(color=INK_2, width=1, dash="dot"),
                      annotation_text=reference_label, annotation_position="bottom right",
                      annotation_font=dict(color=INK_2, size=11))
    fig.update_yaxes(tickformat=".0%" if pct else ".1f", ticksuffix="" if pct else "x", title_text=None)
    years = sorted({f"FY{v['fiscal_year']}" for r in cmp["companies"] for v in r["values"]})
    fig.update_xaxes(title_text="Fiscal year (each company's own year-end)", type="category",
                     categoryorder="array", categoryarray=years)
    return _layout(fig, height=360)


# ---------------------------------------------------------------- company vs. peer median, all ratios
def percentile_strip(metrics: dict) -> go.Figure:
    """Where the company sits inside its cluster (0-100 percentile) on every ratio that has one."""
    rows = [(m["name"], m["cluster_percentile"], m["assessment"]) for m in metrics.values()
            if m.get("cluster_percentile") is not None]
    rows.sort(key=lambda r: r[1])
    color = {"better than peers": STATUS["good"], "worse than peers": STATUS["critical"]}
    fig = go.Figure()
    fig.add_vrect(x0=25, x1=75, fillcolor="#f4f6f9", line_width=0, layer="below")
    fig.add_trace(go.Scatter(
        x=[r[1] for r in rows], y=[r[0] for r in rows], mode="markers",
        marker=dict(size=11, color=[color.get(r[2], BLUE) for r in rows], line=dict(color=SURFACE, width=2),
                    symbol=["triangle-up" if r[2] == "better than peers" else "triangle-down"
                            if r[2] == "worse than peers" else "circle" for r in rows]),
        customdata=[r[2] or "" for r in rows],
        hovertemplate="<b>%{y}</b><br>Percentile in cluster: %{x}<br>%{customdata}<extra></extra>",
        showlegend=False,
    ))
    fig.add_vline(x=50, line=dict(color=INK_2, width=1, dash="dot"))
    fig.update_xaxes(range=[-3, 103], title_text="Percentile within peer cluster (shaded = middle half)",
                     tickvals=[0, 25, 50, 75, 100])
    return _layout(fig, height=40 + 30 * len(rows), margin=dict(l=10, r=10, t=10, b=10))


# ---------------------------------------------------------------- unsupervised notebook results
def k_scan(scan: pd.DataFrame, chosen: int | None) -> go.Figure:
    """Silhouette (left axis) and inertia (right axis) for each k, chosen k marked."""
    from plotly.subplots import make_subplots
    k = scan.index.astype(int)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=k, y=scan["silhouette"], name="Silhouette (higher = better separated)",
                             mode="lines+markers", line=dict(color=BLUE, width=2),
                             hovertemplate="k=%{x}<br>silhouette %{y:.3f}<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=k, y=scan["inertia"], name="Inertia (elbow)", mode="lines+markers",
                             line=dict(color=CONTEXT, width=2),
                             hovertemplate="k=%{x}<br>inertia %{y:.0f}<extra></extra>"), secondary_y=True)
    if chosen:
        fig.add_vline(x=chosen, line=dict(color=ORANGE, dash="dot"), annotation_text=f"chosen k={chosen}",
                      annotation_font_color=ORANGE)
    fig.update_xaxes(title_text="number of clusters k", dtick=1)
    fig.update_yaxes(title_text="silhouette", secondary_y=False)
    fig.update_yaxes(title_text="inertia", secondary_y=True, showgrid=False)
    return _layout(fig, height=320)


def pca_variance(pca: pd.DataFrame, n_kept: int | None) -> go.Figure:
    """Variance explained per component (bars) and cumulative (line), kept components highlighted."""
    pcs = list(pca.index)
    kept = [i < (n_kept or 0) for i in range(len(pcs))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=pcs, y=pca["explained"], name="Each component",
                         marker_color=[BLUE if k else CONTEXT for k in kept],
                         hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=pcs, y=pca["cumulative"], name="Cumulative", mode="lines+markers",
                             line=dict(color=INK_2, width=2), hovertemplate="up to %{x}: %{y:.1%}<extra></extra>"))
    fig.add_hline(y=0.9, line=dict(color=ORANGE, dash="dot"), annotation_text="90% threshold",
                  annotation_font_color=ORANGE)
    fig.update_yaxes(tickformat=".0%", title_text="share of variance")
    return _layout(fig, height=320)
