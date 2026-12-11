"""
charts.py - all Plotly figures in one place, with one consistent dark-navy style.
Each function takes plain data (dict / DataFrame) and returns a plotly Figure,
so pages stay short and the charts can be unit-tested.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Colour roles are kept consistent across the whole app.
NORMAL = "#3fb950"      # green  = normal traffic
ATTACK = "#f85149"      # red    = attack
RULE = "#f2a93b"        # amber  = rule-based detector
RF = "#4c9aff"          # blue   = Random Forest
LR = "#8b98ad"          # grey   = Logistic Regression baseline
HYBRID = "#b388ff"      # violet = hybrid
MODEL_COLORS = {"Rule-Based": RULE, "Random Forest": RF,
                "Logistic Regression": LR, "Hybrid (Rules OR ML)": HYBRID}
CATEGORY_COLORS = {"Normal": NORMAL, "DoS": "#f85149", "Probe": "#f2a93b",
                   "R2L": "#b388ff", "U2R": "#ff7eb6", "Unknown": "#8b98ad"}
RISK_COLORS = {"Low Risk": NORMAL, "Medium Risk": "#d29922", "High Risk": ATTACK}

_TEXT = "#c9d4e5"
_GRID = "#1f2d44"


def style(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=_TEXT, size=12),
        margin=dict(l=10, r=10, t=40, b=10), showlegend=legend,
        legend=dict(orientation="h", y=-0.18, x=0),
        title=dict(font=dict(size=14)),
    )
    fig.update_xaxes(gridcolor=_GRID, zerolinecolor=_GRID)
    fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID)
    return fig


def donut(labels, values, colors, title: str, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Pie(labels=list(labels), values=list(values), hole=0.62,
                           marker=dict(colors=list(colors), line=dict(color="#0b1220", width=2)),
                           textinfo="label+percent", sort=False))
    fig.update_layout(title=title)
    return style(fig, height, legend=False)


def bar(labels, values, title: str, color=RF, colors=None, horizontal=False,
        height: int = 320, ytitle: str = "") -> go.Figure:
    marker = dict(color=list(colors) if colors else color)
    if horizontal:
        fig = go.Figure(go.Bar(y=list(labels), x=list(values), orientation="h", marker=marker))
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(go.Bar(x=list(labels), y=list(values), marker=marker))
        fig.update_yaxes(title=ytitle)
    fig.update_layout(title=title)
    return style(fig, height, legend=False)


def grouped_metrics(table: pd.DataFrame, metrics: list[str], title: str, height: int = 360) -> go.Figure:
    """table: one row per model (column 'Model'), one column per metric."""
    fig = go.Figure()
    for _, row in table.iterrows():
        fig.add_bar(name=row["Model"], x=metrics, y=[row[m] for m in metrics],
                    marker_color=MODEL_COLORS.get(row["Model"], LR),
                    text=[f"{row[m]:.3f}" for m in metrics], textposition="outside")
    fig.update_layout(title=title, barmode="group", yaxis=dict(range=[0, 1.12]))
    return style(fig, height)


def confusion_matrix_fig(cm, title: str, height: int = 330) -> go.Figure:
    """cm = [[TN, FP], [FN, TP]]  (rows = actual, columns = predicted)."""
    labels = ["Normal", "Attack"]
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale=[[0, "#10192b"], [1, "#2f81f7"]],
        text=[[f"{v:,}" for v in row] for row in cm], texttemplate="%{text}",
        textfont=dict(size=16), showscale=False,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{z:,}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual")
    fig.update_yaxes(autorange="reversed")
    return style(fig, height, legend=False)


def roc_fig(models: dict, height: int = 380) -> go.Figure:
    """ROC curves for scored models; rule-based/hybrid are single operating POINTS."""
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#4b5b75"),
                    name="Random guess", hoverinfo="skip")
    for name, m in models.items():
        color = MODEL_COLORS.get(name, LR)
        if m.get("roc"):
            fig.add_scatter(x=m["roc"]["fpr"], y=m["roc"]["tpr"], mode="lines", line=dict(color=color, width=2.5),
                            name=f"{name} (AUC {m['roc_auc']:.3f})")
        else:
            fig.add_scatter(x=[m["false_positive_rate"]], y=[m["detection_rate"]], mode="markers",
                            marker=dict(size=12, symbol="diamond", color=color), name=f"{name} (single point)")
    fig.update_layout(title="ROC curve / operating points", xaxis_title="False positive rate",
                      yaxis_title="Detection rate (recall)")
    return style(fig, height)


def feature_importance_fig(items: list[dict], top: int = 15, height: int = 440) -> go.Figure:
    top_items = items[:top]
    return bar([i["feature"] for i in top_items], [i["importance"] for i in top_items],
               f"Random Forest feature importance (top {len(top_items)})", color=RF,
               horizontal=True, height=height)


def category_rates_fig(per_category: dict, models: list[str], height: int = 360) -> go.Figure:
    cats = ["DoS", "Probe", "R2L", "U2R"]
    fig = go.Figure()
    for name in models:
        data = per_category.get(name, {})
        fig.add_bar(name=name, x=cats, y=[data.get(c, {}).get("rate", 0) for c in cats],
                    marker_color=MODEL_COLORS.get(name, LR),
                    text=[f"{data.get(c, {}).get('rate', 0):.1%}" for c in cats], textposition="outside")
    fig.update_layout(title="Detection rate per attack category", barmode="group",
                      yaxis=dict(range=[0, 1.15], tickformat=".0%"))
    return style(fig, height)


def timeline_fig(runs: pd.DataFrame, height: int = 320) -> go.Figure:
    """Attack share per saved run (history)."""
    runs = runs.sort_values("run_id")
    fig = go.Figure(go.Bar(x=[f"#{r}" for r in runs["run_id"]], y=runs["attack_pct"],
                           marker_color=ATTACK,
                           customdata=runs[["source_name", "n_records"]],
                           hovertemplate="Run %{x}<br>%{customdata[0]}<br>%{customdata[1]:,} records"
                                         "<br>Attack share %{y:.1f}%<extra></extra>"))
    fig.update_layout(title="Attack share per saved analysis run", yaxis_title="% flagged as attack",
                      xaxis_title="Run")
    return style(fig, height, legend=False)
