"""
Plotly figure builders. Pure functions of (data, palette) so they are reusable
across tabs and testable without a browser.

Conventions: one y-scale per panel (never dual axes), tiers double-encoded with
colour + marker shape, thin marks with surface-coloured separators, and a hover
layer on every mark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ui.theme import TIER_ORDER, TIER_SYMBOLS, Palette, plotly_layout, sequential_scale

RULE_LABELS = {"rule_velocity_spike": "Burst of payments", "rule_amount_outlier": "Unusually large amount",
               "rule_structuring": "Split payments under $10k"}


def _short(text: str, n: int = 150) -> str:
    text = str(text or "")
    return text if len(text) <= n else text[: n - 1] + "…"


# --------------------------------------------------------------------------- #
# Amount vs ML anomaly score (selection-enabled)
# --------------------------------------------------------------------------- #
def scatter_amount_vs_ml(df: pd.DataFrame, p: Palette, highlight: set[str] | None = None,
                         max_low: int = 4_000, y_col: str = "ml_anomaly_score",
                         y_label: str = "Unusual-activity score (0-100)", max_points: int = 12_000) -> go.Figure:
    plot_df = df
    low = df["risk_tier"].astype(str) == "Low"
    if low.sum() > max_low:  # keep the browser responsive; all non-Low points always shown
        plot_df = pd.concat([df[~low], df[low].sample(max_low, random_state=42)])
    if len(plot_df) > max_points:  # large ledgers: keep every highlighted and top-triage point
        keep = plot_df["txn_id"].isin(highlight) if highlight else pd.Series(False, index=plot_df.index)
        top = plot_df.nlargest(max_points, "triage_score").index
        plot_df = plot_df[keep | plot_df.index.isin(top)]

    fig = go.Figure()
    for tier in TIER_ORDER:
        t = plot_df[plot_df["risk_tier"].astype(str) == tier]
        if t.empty:
            continue
        is_hl = t["txn_id"].isin(highlight) if highlight else pd.Series(True, index=t.index)
        rules = t["rules_triggered"].replace("", "none")
        reason = t["audit_reason"].map(_short)
        fig.add_trace(go.Scattergl(
            x=t["amount"], y=t[y_col], mode="markers", name=tier,
            marker=dict(
                size=np.where(is_hl, 9, 6), symbol=TIER_SYMBOLS[tier], color=p.tiers[tier],
                opacity=np.where(is_hl, 0.92, 0.16) if highlight else 0.82,
                line=dict(width=1, color=p.surface),
            ),
            customdata=np.stack([t["txn_id"], t["account_id"], t["triage_score"], rules, reason,
                                 t["timestamp"].astype(str).str[:16]], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                "%{customdata[5]}<br>"
                "Amount <b>$%{x:,.2f}</b> · Score %{y:.0f} · Risk score <b>%{customdata[2]:.0f}</b><br>"
                "Controls: %{customdata[3]}<br>"
                "<span style='font-size:11px'>%{customdata[4]}</span><extra>" + tier + "</extra>"
            ),
        ))
    fig.update_layout(**plotly_layout(p, 460, dragmode="lasso", clickmode="event+select"))
    fig.update_xaxes(type="log", title_text="Payment amount (USD)", tickprefix="$")
    fig.update_yaxes(title_text=y_label, range=[-3, 103])
    return fig


# --------------------------------------------------------------------------- #
# Control rule breakdown + overlap
# --------------------------------------------------------------------------- #
def _model_flag(df: pd.DataFrame) -> pd.Series:
    flag = df["ml_flag"] == 1
    if "gb_flag" in df.columns:
        flag |= df["gb_flag"] == 1
    return flag


def rule_breakdown(df: pd.DataFrame, p: Palette, rule_labels: dict[str, str] | None = None) -> go.Figure:
    has_gt = "ground_truth_anomaly" in df.columns
    rows = []
    for col, label in (rule_labels or RULE_LABELS).items():
        hit = df[col] == 1
        tp = int((hit & (df["ground_truth_anomaly"] == 1)).sum()) if has_gt else int(hit.sum())
        rows.append((label, tp, int(hit.sum()) - tp if has_gt else 0))
    ml_only = (df["rule_flag"] == 0) & _model_flag(df)
    tp = int((ml_only & (df["ground_truth_anomaly"] == 1)).sum()) if has_gt else int(ml_only.sum())
    rows.append(("AI only", tp, int(ml_only.sum()) - tp if has_gt else 0))
    b = pd.DataFrame(rows, columns=["control", "confirmed", "fp"])
    b["total"] = b["confirmed"] + b["fp"]
    b = b.sort_values("total")

    fig = go.Figure()
    series = [("confirmed", "Real fraud" if has_gt else "Flagged", p.accent)]
    if has_gt:
        series.append(("fp", "False alarm", p.neutral))
    for col, name, color in series:
        fig.add_bar(y=b["control"], x=b[col], name=name, orientation="h",
                    marker=dict(color=color, line=dict(color=p.surface, width=2)),
                    hovertemplate="%{y}<br>" + name + ": <b>%{x:,}</b><extra></extra>")
    fig.add_scatter(y=b["control"], x=b["total"], mode="text", showlegend=False, hoverinfo="skip",
                    text=[f"  {v:,}" for v in b["total"]], textposition="middle right",
                    textfont=dict(color=p.text_2, size=11))
    fig.update_layout(**plotly_layout(p, 330, barmode="stack", bargap=0.38, legend_traceorder="normal"))
    fig.update_xaxes(title_text="Exceptions", range=[0, max(1, b["total"].max()) * 1.22])
    return fig


def rule_overlap_heatmap(df: pd.DataFrame, p: Palette, rule_labels: dict[str, str] | None = None) -> go.Figure:
    """Co-occurrence counts between controls, the model flags and (if present) ground truth."""
    cols = {**(rule_labels or RULE_LABELS), "ml_flag": "Unusual activity"}
    if "gb_flag" in df.columns:
        cols["gb_flag"] = "Fraud model"
    if "ground_truth_anomaly" in df.columns:
        cols["ground_truth_anomaly"] = "Ground truth"
    m = df[list(cols)].astype(int)
    co = m.T.dot(m)
    labels = list(cols.values())
    z = co.to_numpy()
    text = [[f"{v:,}" for v in row] for row in z]
    zmax = max(1, z.max())
    fig = go.Figure(go.Heatmap(
        z=np.log1p(z), x=labels, y=labels, colorscale=sequential_scale(p), showscale=False,
        xgap=2, ygap=2, customdata=z,
        hovertemplate="%{y} ∩ %{x}: <b>%{customdata:,}</b> transactions<extra></extra>",
        zmin=0, zmax=np.log1p(zmax),
    ))
    # Per-cell ink: the ramp runs surface -> strong, so the label colour flips past the
    # midpoint to stay legible on both ends (light ramp: dark->white; dark ramp: light->navy).
    frac = np.log1p(z) / np.log1p(zmax)
    strong_ink = "#ffffff" if p.mode == "light" else "#0b1220"
    annotations = [
        dict(x=labels[j], y=labels[i], text=text[i][j], showarrow=False,
             font=dict(size=11, color=strong_ink if frac[i, j] > 0.55 else p.text))
        for i in range(len(labels)) for j in range(len(labels))
    ]
    fig.update_layout(**plotly_layout(p, 330 + 18 * max(0, len(labels) - 5), margin=dict(l=8, r=8, t=16, b=8)),
                      annotations=annotations)
    fig.update_xaxes(showgrid=False, side="bottom")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


# --------------------------------------------------------------------------- #
# Time-series anomaly pulse
# --------------------------------------------------------------------------- #
def anomaly_pulse(df: pd.DataFrame, p: Palette, freq: str = "D", headline_col: str = "rule_structuring",
                  headline_label: str = "Split payments under $10k") -> go.Figure:
    """Exceptions per period by tier (top) and rolling 24h headline-control alerts (bottom)."""
    exc = df[df["is_exception"] == 1].copy()
    exc["period"] = pd.to_datetime(exc["timestamp"]).dt.floor(freq)
    exc["risk_tier"] = exc["risk_tier"].astype(str)
    counts = (exc.groupby(["period", "risk_tier"], observed=True).size()
              .unstack(fill_value=0).reindex(columns=TIER_ORDER, fill_value=0))

    s = df.loc[df[headline_col] == 1, ["timestamp"]].copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"])
    start, end = pd.to_datetime(df["timestamp"]).min().floor("h"), pd.to_datetime(df["timestamp"]).max().ceil("h")
    hourly = s.set_index("timestamp").assign(n=1)["n"].resample("h").sum() if len(s) else pd.Series(dtype=float)
    hourly = hourly.reindex(pd.date_range(start, end, freq="h"), fill_value=0)
    rolling = hourly.rolling(24, min_periods=1).sum()

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        row_heights=[0.66, 0.34],
                        subplot_titles=(f"Exceptions per {'day' if freq == 'D' else 'hour'} by risk tier",
                                        f"{headline_label} alerts · rolling 24h"))
    for tier in ["Medium", "High", "Critical"]:
        if tier in counts:
            fig.add_bar(x=counts.index, y=counts[tier], name=tier, marker_color=p.tiers[tier],
                        marker_line=dict(color=p.surface, width=1 if freq == "h" else 2),
                        hovertemplate="%{x|%b %d %H:%M}<br>" + tier + ": <b>%{y:,}</b><extra></extra>",
                        row=1, col=1)
    fig.add_scatter(x=rolling.index, y=rolling.values, mode="lines", name=f"{headline_label} (24h)",
                    line=dict(color=p.tiers["Critical"], width=2, shape="spline", smoothing=0.4),
                    fill="tozeroy", fillcolor=p.tiers["Critical"] + "22", showlegend=False,
                    hovertemplate="%{x|%b %d %H:00}<br>" + headline_label
                    + " alerts (24h): <b>%{y:.0f}</b><extra></extra>",
                    row=2, col=1)
    layout = plotly_layout(p, 490, barmode="stack", bargap=0.18, hovermode="x unified",
                           margin=dict(l=8, r=12, t=74, b=8))
    layout["legend"] = {**layout["legend"], "y": 1.13}
    fig.update_layout(**{k: v for k, v in layout.items() if k not in ("xaxis", "yaxis")})
    fig.update_xaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11))
    fig.update_yaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11), zeroline=False)
    fig.update_annotations(font=dict(color=p.text_2, size=12), x=0, xanchor="left")
    return fig


def pulse_from_hourly(hourly: pd.DataFrame, p: Palette, freq: str = "D",
                      headline_label: str = "Headline control") -> go.Figure:
    """Same figure as `anomaly_pulse`, built from pre-aggregated hourly gold data (any ledger size)."""
    h = hourly.copy()
    h["period"] = pd.to_datetime(h["period"]).dt.floor(freq)
    h["risk_tier"] = h["risk_tier"].astype(str)
    counts = (h.groupby(["period", "risk_tier"])["exceptions"].sum().unstack(fill_value=0)
              .reindex(columns=TIER_ORDER, fill_value=0))
    head = hourly.groupby(pd.to_datetime(hourly["period"]))["headline"].sum().sort_index()
    head = head.reindex(pd.date_range(head.index.min(), head.index.max(), freq="h"), fill_value=0)
    rolling = head.rolling(24, min_periods=1).sum()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.66, 0.34],
                        subplot_titles=(f"Exceptions per {'day' if freq == 'D' else 'hour'} by risk tier",
                                        f"{headline_label} alerts · rolling 24h"))
    for tier in ["Medium", "High", "Critical"]:
        if tier in counts:
            fig.add_bar(x=counts.index, y=counts[tier], name=tier, marker_color=p.tiers[tier],
                        marker_line=dict(color=p.surface, width=1 if freq == "h" else 2),
                        hovertemplate="%{x|%b %d %H:%M}<br>" + tier + ": <b>%{y:,.0f}</b><extra></extra>",
                        row=1, col=1)
    fig.add_scatter(x=rolling.index, y=rolling.values, mode="lines", showlegend=False,
                    line=dict(color=p.tiers["Critical"], width=2, shape="spline", smoothing=0.4),
                    fill="tozeroy", fillcolor=p.tiers["Critical"] + "22",
                    hovertemplate="%{x|%b %d %H:00}<br>" + headline_label + " (24h): <b>%{y:,.0f}</b><extra></extra>",
                    row=2, col=1)
    layout = plotly_layout(p, 490, barmode="stack", bargap=0.18, hovermode="x unified",
                           margin=dict(l=8, r=12, t=74, b=8))
    layout["legend"] = {**layout["legend"], "y": 1.13}
    fig.update_layout(**{k: v for k, v in layout.items() if k not in ("xaxis", "yaxis")})
    fig.update_xaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11))
    fig.update_yaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11), zeroline=False)
    fig.update_annotations(font=dict(color=p.text_2, size=12), x=0, xanchor="left")
    return fig


# --------------------------------------------------------------------------- #
# Model benchmark
# --------------------------------------------------------------------------- #
def benchmark_chart(metrics: dict, p: Palette) -> go.Figure:
    comp = pd.DataFrame(metrics["comparison"])
    labelled = comp["precision"].notna().all()
    comp["label"] = comp["approach"].str.replace(" ", "<br>", n=1, regex=False)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.1,
                        subplot_titles=("Precision · Recall · F1" if labelled else "Labels unavailable",
                                        "Review queue size"))
    if labelled:
        measures = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
        for (col, name), color in zip(measures, p.series, strict=False):
            fig.add_bar(x=comp["label"], y=comp[col], name=name, marker_color=color,
                        marker_line=dict(color=p.surface, width=2), text=comp[col].map(lambda v: f"{v:.2f}"),
                        textposition="outside", textfont=dict(color=p.text_2, size=11),
                        hovertemplate="%{x}<br>" + name + ": <b>%{y:.3f}</b><extra></extra>", row=1, col=1)
    colors = [p.accent if a == "Combined score" else p.neutral for a in comp["approach"]]
    fig.add_bar(x=comp["label"], y=comp["flagged"], name="Cases", marker_color=colors, showlegend=False,
                marker_line=dict(color=p.surface, width=2), text=comp["flagged"].map(lambda v: f"{v:,}"),
                textposition="outside", textfont=dict(color=p.text_2, size=11), cliponaxis=False,
                hovertemplate="%{x}<br>Cases to review: <b>%{y:,}</b><extra></extra>", row=1, col=2)
    if len(comp) > 3:
        fig.update_yaxes(type="log", row=1, col=2)
    layout = plotly_layout(p, 380, barmode="group", bargap=0.28, bargroupgap=0.06,
                           margin=dict(l=8, r=12, t=78, b=8))
    layout["legend"] = {**layout["legend"], "y": 1.16}
    fig.update_layout(**{k: v for k, v in layout.items() if k not in ("xaxis", "yaxis")})
    fig.update_xaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11))
    fig.update_yaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11), zeroline=False)
    fig.update_yaxes(range=[0, 1.15], tickformat=".0%", row=1, col=1)
    if len(comp) <= 3:
        fig.update_yaxes(range=[0, comp["flagged"].max() * 1.22 if comp["flagged"].max() else 1], row=1, col=2)
    else:
        top = max(1.0, float(comp["flagged"].max()))
        fig.update_yaxes(range=[0, np.log10(top) + 0.45], row=1, col=2, title_text="log scale",
                         title_font=dict(color=p.text_3, size=10))
    fig.update_annotations(font=dict(color=p.text_2, size=12))
    for ann, x in zip(fig.layout.annotations, [0, 0.72], strict=False):
        ann.update(x=x, xanchor="left")
    return fig


# --------------------------------------------------------------------------- #
# Account deep-dive
# --------------------------------------------------------------------------- #
def account_timeline(acct: pd.DataFrame, p: Palette, selected_txn: str | None = None,
                     context: tuple[str, str] = ("channel", "country")) -> go.Figure:
    fig = go.Figure()
    acct = acct.sort_values("timestamp")
    fig.add_scatter(x=acct["timestamp"], y=acct["amount"], mode="lines", showlegend=False,
                    line=dict(color=p.axis, width=1), hoverinfo="skip")
    for tier in TIER_ORDER:
        t = acct[acct["risk_tier"].astype(str) == tier]
        if t.empty:
            continue
        fig.add_scatter(
            x=t["timestamp"], y=t["amount"], mode="markers", name=tier,
            marker=dict(size=7 + t["triage_score"] / 9, symbol=TIER_SYMBOLS[tier], color=p.tiers[tier],
                        line=dict(width=1.2, color=p.surface), opacity=0.9),
            customdata=np.stack([t["txn_id"], t["triage_score"], t["rules_triggered"].replace("", "none"),
                                 *[t[c].astype(str) if c in t else pd.Series("", index=t.index) for c in context]],
                                axis=-1),
            hovertemplate=("<b>%{customdata[0]}</b> · %{x|%b %d %H:%M}<br>$%{y:,.2f} · %{customdata[3]} · "
                           "%{customdata[4]}<br>Risk score <b>%{customdata[1]:.0f}</b> · %{customdata[2]}"
                           "<extra>" + tier + "</extra>"),
        )
    if selected_txn is not None and (acct["txn_id"] == selected_txn).any():
        r = acct[acct["txn_id"] == selected_txn].iloc[0]
        fig.add_scatter(x=[r["timestamp"]], y=[r["amount"]], mode="markers", showlegend=False,
                        hoverinfo="skip", marker=dict(size=22, color="rgba(0,0,0,0)",
                                                      line=dict(color=p.text, width=2)))
    fig.update_layout(**plotly_layout(p, 330))
    fig.update_yaxes(type="log", title_text="Amount (USD, log)", tickprefix="$")
    fig.update_xaxes(title_text=None)
    return fig


SIGNAL_FEATURES = {
    "ratio_to_account_avg": "Spend vs account typical (x)",
    "txns_last_10m": "Transactions in last 10 min",
    "txns_last_24h": "Transactions in last 24h",
    "is_foreign": "Foreign transaction",
    "is_near_10k": "Near $10k threshold",
    "channel_rarity": "Channel rarity for account",
    "is_off_hours": "Off-hours timing",
}


def feature_signals(row: pd.Series, population: pd.DataFrame, signals=None) -> pd.DataFrame:
    """Percentile of each behavioural feature vs. the whole population (0-100).

    Isolation Forest scores are not additive, so this is presented honestly as
    'how unusual is each signal', not as a SHAP-style attribution.
    """
    if signals is None:
        kinds = {"is_foreign": "binary", "is_near_10k": "binary", "is_off_hours": "binary",
                 "ratio_to_account_avg": "ratio", "channel_rarity": "pct"}
        items = [(c, lbl, kinds.get(c, "count")) for c, lbl in SIGNAL_FEATURES.items()]
    else:
        items = [(s.column, s.label, s.kind) for s in signals]
    out = []
    for col, label, kind in items:
        if col not in population.columns or col not in row.index:
            continue
        val = float(row[col])
        pct = float((population[col] < val).mean() * 100 + (population[col] == val).mean() * 50)
        if kind == "binary":
            pct = 100.0 * (1 - population[col].mean()) if val == 1 else 0.0
            shown = "Yes" if val == 1 else "No"
        elif kind == "ratio":
            shown = f"{val:.1f}x"
        elif kind == "pct":
            shown = f"{val:.0%}"
        elif kind == "money":
            shown = f"${val:,.0f}"
        else:
            shown = f"{val:.0f}"
        out.append({"feature": label, "value": shown, "percentile": round(pct, 1)})
    return pd.DataFrame(out)


def feature_signal_bar(signals: pd.DataFrame, p: Palette,
                       axis_title: str = "Percentile vs all transactions") -> go.Figure:
    s = signals.iloc[::-1]
    colors = [p.tiers["Critical"] if v >= 95 else p.tiers["High"] if v >= 80 else p.neutral
              for v in s["percentile"]]
    fig = go.Figure(go.Bar(
        y=s["feature"], x=s["percentile"], orientation="h",
        marker=dict(color=colors, line=dict(color=p.surface, width=2)),
        text=[f"{v} · p{pct:.0f}" for v, pct in zip(s["value"], s["percentile"], strict=False)], textposition="outside",
        textfont=dict(color=p.text_2, size=11), cliponaxis=False,
        hovertemplate="%{y}<br>Value %{text}<br>More unusual than %{x:.0f}% of transactions<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(p, 300, margin=dict(l=8, r=70, t=10, b=8), showlegend=False))
    fig.update_xaxes(range=[0, 100], title_text=axis_title, ticksuffix="")
    return fig


# --------------------------------------------------------------------------- #
# Investigate + what-if
# --------------------------------------------------------------------------- #
def top_accounts_bar(frame: pd.DataFrame, metric_col: str, metric_label: str, p: Palette,
                     entity_col: str = "account_id") -> go.Figure:
    """Horizontal ranking of accounts (or recipients) returned by a top-N investigation."""
    f = frame.head(25).iloc[::-1]
    fig = go.Figure(go.Bar(
        y=f[entity_col], x=f[metric_col], orientation="h",
        marker=dict(color=p.accent, line=dict(color=p.surface, width=2)),
        customdata=np.stack([f["priority_cases"], f["max_triage"]], axis=1),
        hovertemplate="<b>%{y}</b><br>" + metric_label + ": %{x:,.0f}<br>Priority cases: %{customdata[0]:,}"
                      "<br>Highest risk score: %{customdata[1]:.0f}<extra></extra>"))
    fig.add_scatter(y=f[entity_col], x=f[metric_col], mode="text", showlegend=False, hoverinfo="skip",
                    text=[f"  {v:,.0f}" for v in f[metric_col]], textposition="middle right",
                    textfont=dict(color=p.text_2, size=11))
    fig.update_layout(**plotly_layout(p, max(260, 26 * len(f) + 60), bargap=0.35, showlegend=False))
    fig.update_xaxes(title_text=metric_label, range=[0, max(1, float(f[metric_col].max())) * 1.18])
    return fig


def threshold_tradeoff(curve: pd.DataFrame, p: Palette, current: float) -> go.Figure:
    """Precision/recall (left, shared 0-1 scale) and queue size (right) vs the High cut-off."""
    labelled = curve["precision"].notna().any()
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.09,
                        subplot_titles=("Alerts that were fraud & fraud caught" if labelled
                                        else "Known fraud not available",
                                        "Cases to review"))
    if labelled:
        for col, name, color in (("precision", "Alerts that were fraud", p.series[0]),
                                 ("recall", "Fraud caught", p.series[1])):
            fig.add_scatter(x=curve["threshold"], y=curve[col], mode="lines", name=name,
                            line=dict(color=color, width=2),
                            hovertemplate="High risk from %{x:.0f}<br>" + name + ": <b>%{y:.1%}</b><extra></extra>",
                            row=1, col=1)
    fig.add_scatter(x=curve["threshold"], y=curve["queue"], mode="lines", name="Cases", showlegend=False,
                    line=dict(color=p.accent, width=2), fill="tozeroy", fillcolor=p.accent_soft,
                    hovertemplate="High risk from %{x:.0f}<br>Cases: <b>%{y:,}</b><extra></extra>", row=1, col=2)
    for col in (1, 2):
        fig.add_vline(x=current, line=dict(color=p.text_3, width=1, dash="dot"), row=1, col=col)
    layout = plotly_layout(p, 320, margin=dict(l=8, r=12, t=70, b=8), hovermode="x unified")
    layout["legend"] = {**layout["legend"], "y": 1.17}
    fig.update_layout(**{k: v for k, v in layout.items() if k not in ("xaxis", "yaxis")})
    fig.update_xaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11),
                     title_text="High risk starts at (risk score)", title_font=dict(color=p.text_2, size=11))
    fig.update_yaxes(gridcolor=p.grid, linecolor=p.axis, tickfont=dict(color=p.text_2, size=11), zeroline=False)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%", row=1, col=1)
    fig.update_annotations(font=dict(color=p.text_2, size=12))
    for ann, x in zip(fig.layout.annotations, [0, 0.64], strict=False):
        ann.update(x=x, xanchor="left")
    return fig


def scenario_comparison(rows: pd.DataFrame, p: Palette) -> go.Figure:
    """Priority queue per saved scenario, annotated with recall where labels exist."""
    fig = go.Figure(go.Bar(
        x=rows["Scenario"], y=rows["Priority queue"],
        marker=dict(color=[p.neutral] + [p.accent] * (len(rows) - 1), line=dict(color=p.surface, width=2)),
        text=[f"{q:,}" + (f" · {r:.0%} caught" if pd.notna(r) else "")
              for q, r in zip(rows["Priority queue"], rows["Triage recall"], strict=False)],
        textposition="outside", textfont=dict(color=p.text_2, size=11),
        hovertemplate="<b>%{x}</b><br>Priority queue: %{y:,}<extra></extra>"))
    fig.update_layout(**plotly_layout(p, 280, bargap=0.45, showlegend=False))
    fig.update_yaxes(title_text="Critical + High cases", range=[0, max(1, rows["Priority queue"].max()) * 1.25])
    return fig
