"""
Model Lab and pipeline figures: PR/ROC curves, calibration, capacity, importance,
confidence intervals, the time split and stage timings. Pure functions of
(metrics, palette) like `ui.charts`, so they are testable without a browser.
"""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ui.theme import Palette, plotly_layout

# Fixed identity per model so a colour never changes meaning between charts.
MODEL_ORDER = ["Combined score", "AI fraud model", "AI model (no balance data)", "Unusual-activity detector",
               "Fixed rules", "Existing bank flag"]


def model_colors(p: Palette) -> dict[str, str]:
    return {"Combined score": p.accent, "AI fraud model": p.series[1], "AI model (no balance data)": p.series[2],
            "Unusual-activity detector": p.tiers["Medium"],
            "Fixed rules": p.neutral, "Existing bank flag": p.text_3}


def _ordered(names) -> list[str]:
    names = list(names)
    return sorted(names, key=lambda n: MODEL_ORDER.index(n) if n in MODEL_ORDER else 99)


def _finish(fig: go.Figure, p: Palette, height: int, **kw) -> go.Figure:
    layout = plotly_layout(p, height, **kw)
    fig.update_layout(**{k: v for k, v in layout.items() if k not in ("xaxis", "yaxis")})
    fig.update_xaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11), zeroline=False,
                     title_font=dict(color=p.text_2, size=12))
    fig.update_yaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11), zeroline=False,
                     title_font=dict(color=p.text_2, size=12))
    return fig


def pr_curves(curves: dict, p: Palette) -> go.Figure:
    colors = model_colors(p)
    fig = go.Figure()
    prevalence = None
    for name in _ordered(curves):
        c = curves[name]
        if not c.get("recall"):
            continue
        prevalence = c.get("prevalence", prevalence)
        ap = c.get("average_precision")
        fig.add_scatter(x=c["recall"], y=c["precision"], mode="lines", name=f"{name} · AP {ap:.3f}",
                        line=dict(color=colors.get(name, p.neutral), width=2.2 if name == "Combined score" else 2),
                        hovertemplate=f"{escape(name)}<br>Recall %{{x:.1%}} · Precision %{{y:.1%}}<extra></extra>")
    if prevalence:
        fig.add_hline(y=prevalence, line=dict(color=p.text_3, width=1, dash="dot"),
                      annotation_text=f"No-skill baseline ({prevalence:.2%})", annotation_position="top right",
                      annotation_font=dict(color=p.text_3, size=10))
    fig = _finish(fig, p, 400, legend=dict(orientation="v", x=0.01, y=0.02, xanchor="left", yanchor="bottom",
                                          bgcolor=p.surface + "cc", font=dict(color=p.text_2, size=11)))
    fig.update_xaxes(title_text="Recall", range=[0, 1.01], tickformat=".0%")
    fig.update_yaxes(title_text="Precision", range=[0, 1.04], tickformat=".0%")
    return fig


def roc_curves(roc: dict, aucs: dict, p: Palette) -> go.Figure:
    colors = model_colors(p)
    fig = go.Figure()
    for name in _ordered(roc):
        c = roc[name]
        if not c.get("fpr"):
            continue
        auc = aucs.get(name)
        fig.add_scatter(x=c["fpr"], y=c["tpr"], mode="lines",
                        name=f"{name}" + (f" · AUC {auc:.3f}" if auc is not None else ""),
                        line=dict(color=colors.get(name, p.neutral), width=2),
                        hovertemplate=f"{escape(name)}<br>FPR %{{x:.3%}} · TPR %{{y:.1%}}<extra></extra>")
    fig.add_scatter(x=[1e-5, 1], y=[1e-5, 1], mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=p.text_3, width=1, dash="dot"))
    fig = _finish(fig, p, 400, legend=dict(orientation="v", x=0.99, y=0.02, xanchor="right", yanchor="bottom",
                                          bgcolor=p.surface + "cc", font=dict(color=p.text_2, size=11)))
    fig.update_xaxes(title_text="False-positive rate (log scale)", type="log", range=[-5, 0])
    fig.update_yaxes(title_text="True-positive rate", range=[0, 1.02], tickformat=".0%")
    return fig


def calibration_plot(cal: dict, p: Palette, label: str = "Fraud model") -> go.Figure:
    bins = pd.DataFrame(cal.get("bins", []))
    fig = go.Figure()
    lo = 1e-5
    if not bins.empty:
        b = bins.copy()
        b["predicted"] = b["predicted"].clip(lower=lo)
        b["observed"] = b["observed"].clip(lower=lo)
        fig.add_scatter(x=b["predicted"], y=b["observed"], mode="lines+markers", name=label,
                        line=dict(color=p.accent, width=2), marker=dict(size=9, line=dict(color=p.surface, width=2)),
                        customdata=b["n"],
                        hovertemplate="Predicted %{x:.4%} · Observed %{y:.4%}<br>%{customdata:,} transactions"
                                      "<extra></extra>")
    fig.add_scatter(x=[lo, 1], y=[lo, 1], mode="lines", name="Perfect calibration", hoverinfo="skip",
                    line=dict(color=p.text_3, width=1, dash="dot"))
    fig = _finish(fig, p, 360)
    fig.update_xaxes(title_text="Mean predicted probability (log)", type="log", range=[-5, 0])
    fig.update_yaxes(title_text="Observed fraud rate (log)", type="log", range=[-5, 0])
    return fig


def capacity_chart(capacity: dict, p: Palette, value: bool = False) -> go.Figure:
    colors = model_colors(p)
    key = "value_recall" if value else "recall"
    fig = go.Figure()
    for name in _ordered(capacity):
        rows = pd.DataFrame(capacity[name])
        if rows.empty:
            continue
        fig.add_scatter(x=rows["k"], y=rows[key], mode="lines", name=name,
                        line=dict(color=colors.get(name, p.neutral), width=2),
                        customdata=rows["precision"],
                        hovertemplate=f"{escape(name)}<br>Top %{{x:,}} alerts reviewed<br>"
                                      f"{'Value recall' if value else 'Recall'} %{{y:.1%}} · "
                                      "precision %{customdata:.1%}<extra></extra>")
    fig = _finish(fig, p, 360, hovermode="x unified")
    fig.update_xaxes(title_text="Alerts an analyst team can review (log scale)", type="log")
    fig.update_yaxes(title_text="Share of fraud $ caught" if value else "Share of fraud cases caught",
                     range=[0, 1.03], tickformat=".0%")
    return fig


def importance_bar(items: list[dict], p: Palette, top: int = 12, color: str | None = None) -> go.Figure:
    f = pd.DataFrame(items).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        y=f["feature"], x=f["importance"], orientation="h",
        marker=dict(color=color or p.accent, line=dict(color=p.surface, width=2)),
        error_x=dict(type="data", array=f["std"], color=p.text_3, thickness=1, width=3),
        hovertemplate="%{y}<br>Drop in PR-AUC when shuffled: <b>%{x:.4f}</b><extra></extra>"))
    fig = _finish(fig, p, max(260, 26 * len(f) + 60), showlegend=False)
    fig.update_xaxes(title_text="Permutation importance (drop in average precision)")
    return fig


def ci_forest(comparison: list[dict], p: Palette) -> go.Figure:
    """Point estimates with 95% bootstrap intervals for precision and recall."""
    rows = [r for r in comparison if r.get("precision_ci")]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Alerts that were fraud · likely range", "Fraud caught · likely range"))
    colors = model_colors(p)
    names = [r["approach"] for r in rows][::-1]
    for col, metric, label in ((1, "precision", "Alerts that were fraud"), (2, "recall", "Fraud caught")):
        for r in rows:
            lo, hi = r[f"{metric}_ci"]
            c = colors.get(r["approach"], p.neutral)
            fig.add_scatter(x=[lo, hi], y=[r["approach"]] * 2, mode="lines", showlegend=False, hoverinfo="skip",
                            line=dict(color=c, width=6), opacity=0.35, row=1, col=col)
            fig.add_scatter(x=[r[metric]], y=[r["approach"]], mode="markers", showlegend=False,
                            marker=dict(color=c, size=11, line=dict(color=p.surface, width=2)),
                            hovertemplate=f"{escape(r['approach'])}<br>{label} <b>{r[metric]:.1%}</b>"
                                          f"<br>Likely between {lo:.1%} and {hi:.1%}<extra></extra>", row=1, col=col)
    fig = _finish(fig, p, 60 + 46 * max(1, len(rows)), margin=dict(l=8, r=12, t=40, b=8))
    fig.update_xaxes(range=[-0.02, 1.02], tickformat=".0%")
    fig.update_yaxes(categoryorder="array", categoryarray=names)
    fig.update_annotations(font=dict(color=p.text_2, size=12), x=None)
    for ann, x in zip(fig.layout.annotations, [0, 0.53], strict=False):
        ann.update(x=x, xanchor="left")
    return fig


def split_timeline(hourly: pd.DataFrame, split: dict, p: Palette, base: pd.Timestamp) -> go.Figure:
    """Daily volume and fraud with the train / validation / out-of-time test windows shaded."""
    h = hourly.copy()
    h["day"] = pd.to_datetime(h["period"]).dt.floor("D")
    daily = h.groupby("day").agg(transactions=("transactions", "sum"), frauds=("frauds", "sum")).reset_index()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45])
    fig.add_bar(x=daily["day"], y=daily["transactions"], marker_color=p.neutral, showlegend=False,
                marker_line=dict(color=p.surface, width=1),
                hovertemplate="%{x|%b %d}<br>%{y:,} payments<extra></extra>", row=1, col=1)
    fig.add_bar(x=daily["day"], y=daily["frauds"], marker_color=p.tiers["Critical"], showlegend=False,
                marker_line=dict(color=p.surface, width=1),
                hovertemplate="%{x|%b %d}<br>%{y:,} frauds<extra></extra>", row=2, col=1)
    shades = {"train": (p.accent, "Learning days"), "valid": (p.tiers["High"], "Tuning"),
              "test": (p.tiers["Low"], "Test days (never seen)")}
    for key, (color, label) in shades.items():
        if key not in split:
            continue
        s0, s1 = split[key]["steps"]
        x0 = base + pd.Timedelta(hours=s0 - 1)
        x1 = base + pd.Timedelta(hours=s1)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.09, line_width=0, layer="below")
        fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1.0, yref="paper", text=f"<b>{label}</b>", showarrow=False,
                           font=dict(color=color, size=11), yanchor="bottom")
    fig = _finish(fig, p, 380, bargap=0.15, margin=dict(l=8, r=12, t=34, b=8))
    fig.update_yaxes(title_text="Payments a day", row=1, col=1)
    fig.update_yaxes(title_text="Fraud a day", row=2, col=1)
    return fig


STAGE_NAMES = {"fingerprint": "Spot changes", "bronze": "Read in", "contract": "Quality checks",
               "silver": "Clean up + rules", "train": "AI learns", "load_models": "Load AI", "score": "Risk scores",
               "gold": "Save results", "evaluate": "Accuracy test"}


def stage_timings(stages: list[dict], p: Palette) -> go.Figure:
    f = pd.DataFrame(stages)
    f = f.iloc[::-1]
    f["stage"] = f["stage"].map(lambda s: STAGE_NAMES.get(s, s))
    rows = f["rows"].fillna(0) if "rows" in f else pd.Series(0, index=f.index)
    fig = go.Figure(go.Bar(
        y=f["stage"], x=f["seconds"], orientation="h",
        marker=dict(color=p.accent, line=dict(color=p.surface, width=2)),
        customdata=np.stack([rows], axis=-1),
        text=[f"  {s:,.1f}s" for s in f["seconds"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=p.text_2, size=11),
        hovertemplate="%{y}: <b>%{x:,.1f}s</b><br>%{customdata[0]:,.0f} rows<extra></extra>"))
    fig = _finish(fig, p, max(240, 34 * len(f) + 40), showlegend=False, margin=dict(l=8, r=50, t=10, b=8))
    fig.update_xaxes(title_text="Seconds", range=[0, float(f["seconds"].max()) * 1.2 + 0.1])
    return fig


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def lineage_dot(manifest: dict | None, quality: dict | None, metrics: dict, p: Palette) -> str:
    """Graphviz DOT for the medallion lineage, annotated with live row counts and timings."""
    stages = {s["stage"]: s for s in (manifest or {}).get("stages", [])}

    def lab(title: str, stage: str | None = None, extra: str = "") -> str:
        s = stages.get(stage or "", {})
        bits = [f"<b>{escape(title)}</b>"]
        if s.get("rows"):
            bits.append(f"{s['rows']:,} rows")
        if s.get("seconds") is not None and stage:
            bits.append(f"{s['seconds']:,.1f}s")
        if extra:
            bits.append(escape(extra))
        return "<" + "<br/>".join(bits) + ">"

    q = quality or {}
    qs = q.get("summary", {})
    dq = f"{qs.get('pass', 0)} passed · {qs.get('warn', 0)} warning · {qs.get('fail', 0)} failed" if qs else "n/a"
    ds = metrics.get("dataset", {})
    node = (f'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 color="{p.axis}" '
            f'fillcolor="{p.surface}" fontcolor="{p.text}" penwidth=1.2 margin="0.25,0.12"]')
    soft = p.accent + "33"
    graph = f'rankdir={"TB" if manifest else "LR"}; bgcolor="transparent"; nodesep=0.45; ranksep=0.55; newrank=true;'
    ok = f'fillcolor="{p.surface_2}" penwidth=1.8 color="{p.good}"'
    lines = ["digraph G {", graph, node,
             f'edge [color="{p.text_3}" arrowsize=0.7 penwidth=1.1]']
    if manifest:
        src = manifest.get("source", {})
        lines += [
            f'src [label={lab("Your file", extra=_short(str(src.get("file", "")), 24))} fillcolor="{p.surface_2}"]',
            f'bronze [label={lab("1. Read in", "bronze", "raw copy, each row numbered")}]',
            f'dq [label={lab("2. Quality checks", "contract", dq)} {ok}]',
            f'silver [label={lab("3. Clean up + rules", "silver", "add details, apply rules")}]',
            f'train [label={lab("4. AI", "train" if "train" in stages else "load_models", "learn fraud patterns")}'
            f' fillcolor="{soft}"]',
            f'gold [label={lab("5. Risk scores", "score", "risk level + reason")}]',
            f'eval [label={lab("6. Accuracy test", "evaluate", "on later, unseen days")} fillcolor="{soft}"]',
            'app [label=<<b>This app · AI assistant</b>>]',
            "src -> bronze -> dq -> silver; silver -> train; train -> gold -> eval -> app;",
            "silver -> gold [style=dashed];",
            "{rank=same; src; bronze; dq; silver} {rank=same; train; gold; eval; app}",
        ]
    else:
        lines += [
            f'gen [label=<<b>Your file</b><br/>{ds.get("transactions", 0):,} rows>]',
            f'dq [label=<<b>Quality checks</b><br/>{escape(dq)}> {ok}]',
            'rules [label=<<b>Rules</b><br/>simple fraud checks>]',
            f'model [label=<<b>AI</b><br/>spots unusual activity> fillcolor="{soft}"]',
            'gold [label=<<b>Risk scores</b><br/>risk level + reason>]',
            'app [label=<<b>This app · AI assistant</b>>]',
            "gen -> dq -> rules -> model -> gold -> app;",
        ]
    lines.append("}")
    return "\n".join(lines)
