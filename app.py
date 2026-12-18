"""
Executive Audit Dashboard - Bank Transaction Anomaly & Control-Testing Engine.

    streamlit run app.py

Reads the artefacts produced by `./run.sh` (or `python -m src.pipeline`):
    data/scored_transactions.parquet
    data/metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"
SCORED_PATH = DATA_DIR / "scored_transactions.parquet"
METRICS_PATH = DATA_DIR / "metrics.json"

TIER_ORDER = ["Critical", "High", "Medium", "Low"]
# Risk tiers are an ordered *status* scale, so they use the reserved status palette
# (always shown together with the tier name - never colour alone).
TIER_COLORS = {"Critical": "#dc3c3d", "High": "#f18a59", "Medium": "#fbb315", "Low": "#9c9c9c"}

# Categorical slots (validated order) for identity series.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

RULE_FILTERS = {
    "Velocity Spike": "rule_velocity_spike",
    "Amount Outlier": "rule_amount_outlier",
    "Structuring": "rule_structuring",
}
ML_ONLY = "ML-only escalation (no rule)"

QUEUE_COLUMNS = [
    "txn_id", "risk_tier", "triage_score", "account_id", "amount", "rules_triggered",
    "audit_reason", "ml_anomaly_score", "timestamp", "merchant_category", "channel", "country",
]

st.set_page_config(
    page_title="Control-Testing Engine | Audit Dashboard",
    page_icon=":material/policy:",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading scored transactions...")
def load_data(scored_mtime: float, metrics_mtime: float) -> tuple[pd.DataFrame, dict]:
    """Cache keyed on file modification times so a pipeline re-run refreshes the app."""
    df = pd.read_parquet(SCORED_PATH)
    df["risk_tier"] = pd.Categorical(df["risk_tier"], categories=TIER_ORDER, ordered=True)
    metrics = json.loads(METRICS_PATH.read_text())
    return df, metrics


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    """Recessive chrome: hairline grid, quiet axes, system sans, transparent surface."""
    fig.update_layout(
        height=height,
        font=dict(family=FONT, color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=INK_2), title_text=""),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    return fig


# --------------------------------------------------------------------------- #
# Missing-data fallback
# --------------------------------------------------------------------------- #
st.title("Bank Transaction Anomaly & Control-Testing Engine")
st.caption("Automated control testing: DuckDB SQL controls + Isolation Forest risk triage "
           "on a synthetic 30-day ledger with known ground truth.")

if not SCORED_PATH.exists() or not METRICS_PATH.exists():
    st.warning("No scored data found. Generate it first by running the pipeline from the "
               "project root:", icon=":material/warning:")
    st.code("./run.sh            # full pipeline + tests\n"
            "# or\n"
            "python -m src.pipeline", language="bash")
    st.stop()

REQUIRED_SCORED_COLUMNS = {"txn_id", "account_id", "amount", "risk_tier", "triage_score",
                           "ml_anomaly_score", "is_exception", "audit_reason", "rule_flag"}
try:
    df, metrics = load_data(SCORED_PATH.stat().st_mtime, METRICS_PATH.stat().st_mtime)
    stale = REQUIRED_SCORED_COLUMNS - set(df.columns)
    if stale or "comparison" not in metrics or "queue" not in metrics:
        raise ValueError(f"outputs are from an older version (missing: {sorted(stale)[:5]})")
except Exception as exc:  # never leak a traceback to the dashboard
    st.error(f"Could not load pipeline outputs: {exc}. Re-run `./run.sh` to rebuild them.",
             icon=":material/error:")
    st.stop()
comparison = {row["approach"]: row for row in metrics["comparison"]}
queue = metrics["queue"]

# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Filters")
    tiers = st.multiselect("Risk tier", TIER_ORDER, default=["Critical", "High", "Medium"])
    rules_sel = st.multiselect(
        "Control rule triggered",
        list(RULE_FILTERS) + [ML_ONLY],
        help="Leave empty to include every exception. Multiple selections match ANY.",
    )
    min_score = st.slider("Minimum triage score", 0, 100, 0, step=5)
    foreign_only = st.toggle("Foreign transactions only", value=False)
    account_q = st.text_input("Account ID search", placeholder="e.g. ACC00563").strip()
    st.divider()
    st.caption(f"Population: {metrics['dataset']['start']} to {metrics['dataset']['end']}  \n"
               f"Pipeline run: {metrics['generated_at']}")

mask = df["is_exception"].eq(1) & df["risk_tier"].isin(tiers) & df["triage_score"].ge(min_score)
if rules_sel:
    rule_mask = pd.Series(False, index=df.index)
    for label in rules_sel:
        if label == ML_ONLY:
            rule_mask |= df["rule_flag"].eq(0)
        else:
            rule_mask |= df[RULE_FILTERS[label]].eq(1)
    mask &= rule_mask
if foreign_only:
    mask &= df["is_foreign"].eq(1)
if account_q:
    mask &= df["account_id"].str.contains(account_q, case=False, regex=False)

view = df[mask].sort_values("triage_score", ascending=False)

# --------------------------------------------------------------------------- #
# KPI strip
# --------------------------------------------------------------------------- #
rules_m, combined_m = comparison["Static SQL Rules"], comparison["Combined Triage"]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total transactions", f"{len(df):,}", border=True,
          help=f"{metrics['dataset']['accounts']:,} accounts tested over 30 days")
k2.metric("Flagged exceptions", f"{len(view):,}", border=True,
          help="Exceptions matching the current filters (rule hit, ML flag or Medium+ tier)")
k3.metric("Critical / High queue", f"{int(view['risk_tier'].isin(['Critical', 'High']).sum()):,}",
          delta=f"-{queue['queue_reduction_pct']:.1f}% vs rules queue", delta_color="inverse",
          border=True,
          help=f"Full population: {queue['triage_priority_queue']:,} priority cases vs "
               f"{queue['static_rules_queue']:,} static rule alerts")
k4.metric("Precision / Recall", f"{combined_m['precision']:.0%} / {combined_m['recall']:.0%}",
          delta=f"+{(combined_m['precision'] - rules_m['precision']) * 100:.1f} pts precision",
          border=True, help="Combined triage (Critical+High) vs synthetic ground truth")
k5.metric("Est. analyst hours saved", f"{queue['analyst_hours_saved']:.1f} h",
          delta=f"~{queue['analyst_hours_saved_annualized']:.0f} h / year", border=True,
          help=f"Queue reduction x {queue['minutes_per_case']} min per manual review")

tab_overview, tab_queue = st.tabs([":material/monitoring: Executive Overview",
                                   ":material/fact_check: Audit Exception Queue"])

# --------------------------------------------------------------------------- #
# Tab 1 - Executive overview
# --------------------------------------------------------------------------- #
with tab_overview:
    if view.empty:
        st.info("No exceptions match the current filters.")
    else:
        left, right = st.columns([3, 2])

        with left:
            st.subheader("Transaction amount vs ML anomaly score")
            plot_df = view
            if len(plot_df) > 8_000:  # keep the browser responsive when Low is selected
                plot_df = pd.concat([
                    view[view["risk_tier"] != "Low"],
                    view[view["risk_tier"] == "Low"].sample(
                        min(4_000, int((view["risk_tier"] == "Low").sum())), random_state=42),
                ])
            fig = px.scatter(
                plot_df, x="amount", y="ml_anomaly_score", color="risk_tier",
                color_discrete_map=TIER_COLORS, category_orders={"risk_tier": TIER_ORDER},
                log_x=True, render_mode="webgl",
                custom_data=["txn_id", "account_id", "triage_score", "rules_triggered"],
                labels={"amount": "Amount (USD, log scale)", "ml_anomaly_score": "ML anomaly score"},
            )
            fig.update_traces(
                marker=dict(size=8, opacity=0.8, line=dict(width=1, color="#ffffff")),
                hovertemplate=("<b>%{customdata[0]}</b> | %{customdata[1]}<br>"
                               "Amount: $%{x:,.2f}<br>ML score: %{y:.0f}<br>"
                               "Triage: %{customdata[2]:.0f}<br>"
                               "Rules: %{customdata[3]}<extra></extra>"),
            )
            fig.update_xaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig, 440), config={"displaylogo": False})
            if len(plot_df) < len(view):
                st.caption(f"Showing all Critical/High/Medium points and a 4,000-point sample "
                           f"of Low ({len(view):,} filtered exceptions).")

        with right:
            st.subheader("Exceptions by control rule")
            gt = view["ground_truth_anomaly"].eq(1)
            rows = []
            for label, col in RULE_FILTERS.items():
                hit = view[col].eq(1)
                rows.append((label, int((hit & gt).sum()), int((hit & ~gt).sum())))
            ml_only = view["rule_flag"].eq(0)
            rows.append(("ML-only", int((ml_only & gt).sum()), int((ml_only & ~gt).sum())))
            bar_df = pd.DataFrame(rows, columns=["control", "Confirmed anomaly", "False positive"])
            bar_df["total"] = bar_df["Confirmed anomaly"] + bar_df["False positive"]
            bar_df = bar_df.sort_values("total")

            fig = go.Figure()
            for name, color in [("Confirmed anomaly", SERIES[0]), ("False positive", SERIES[1])]:
                fig.add_bar(
                    y=bar_df["control"], x=bar_df[name], name=name, orientation="h",
                    marker=dict(color=color, line=dict(color="#ffffff", width=2)),
                    hovertemplate="%{y}<br>" + name + ": %{x:,}<extra></extra>",
                )
            fig.add_scatter(  # direct total labels at bar ends
                y=bar_df["control"], x=bar_df["total"], mode="text",
                text=[f"  {t:,}" for t in bar_df["total"]], textposition="middle right",
                textfont=dict(color=INK_2), showlegend=False, hoverinfo="skip",
            )
            fig.update_layout(barmode="stack", bargap=0.35, legend_traceorder="normal")
            fig.update_xaxes(title_text="Exceptions (filtered)",
                             range=[0, bar_df["total"].max() * 1.2 if bar_df["total"].max() else 1])
            st.plotly_chart(style_fig(fig, 440), config={"displaylogo": False})
            st.caption("Confirmed vs false positive uses the synthetic ground-truth label "
                       "(available only because the data is simulated).")

    st.subheader("Benchmark: Static rules vs ML vs Combined triage")
    st.caption("Full population, scored against injected ground truth. "
               "Combined triage = Critical + High priority queue.")
    b_left, b_right = st.columns([3, 2])
    with b_left:
        comp_df = pd.DataFrame(metrics["comparison"]).rename(columns={
            "approach": "Approach", "precision": "Precision", "recall": "Recall", "f1": "F1",
            "flagged": "Cases flagged", "true_positives": "True positives",
            "false_positives": "False positives",
        })
        st.dataframe(
            comp_df, hide_index=True,
            column_config={
                "Precision": st.column_config.NumberColumn(format="%.3f"),
                "Recall": st.column_config.NumberColumn(format="%.3f"),
                "F1": st.column_config.NumberColumn(format="%.3f"),
                "Cases flagged": st.column_config.NumberColumn(format="localized"),
                "True positives": st.column_config.NumberColumn(format="localized"),
                "False positives": st.column_config.NumberColumn(format="localized"),
            },
        )
        by_type = pd.DataFrame(metrics["recall_by_anomaly_type"]).T.reset_index()
        by_type.columns = ["Anomaly type", "Count", "Static rules", "Isolation Forest", "Combined triage"]
        by_type["Anomaly type"] = by_type["Anomaly type"].str.replace("_", " ").str.title()
        st.markdown("**Recall by injected anomaly type**")
        pct = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
        st.dataframe(by_type, hide_index=True, column_config={
            "Count": st.column_config.NumberColumn(format="%d"),
            "Static rules": pct, "Isolation Forest": pct, "Combined triage": pct,
        })
    with b_right:
        long = pd.DataFrame(metrics["comparison"]).melt(
            id_vars="approach", value_vars=["precision", "recall", "f1"],
            var_name="metric", value_name="value")
        long["metric"] = long["metric"].map({"precision": "Precision", "recall": "Recall", "f1": "F1"})
        fig = px.bar(long, x="approach", y="value", color="metric", barmode="group",
                     color_discrete_sequence=SERIES, text_auto=".2f",
                     labels={"approach": "", "value": "Score"})
        fig.update_traces(marker_line=dict(color="#ffffff", width=2), textposition="outside",
                          textfont=dict(color=INK_2, size=11),
                          hovertemplate="%{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>")
        fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
        st.plotly_chart(style_fig(fig, 380), config={"displaylogo": False})

    with st.expander("How the triage score works"):
        cfg = metrics["config"]
        st.markdown(
            f"""
- **SQL controls (DuckDB window functions):** velocity spike (4+ txns / 10 min), amount outlier
  (> 3x trailing 30-day average, min. 5 prior txns), structuring (3+ txns of $9,000-$9,999 / 24h).
- **Rule severity (0-100)** scales with breach magnitude, e.g. a 6x outlier outranks a 3.1x one.
- **Isolation Forest** (contamination={cfg['contamination']}, {cfg['n_estimators']} trees,
  seed={cfg['random_state']}) on {len(cfg['features'])} behavioural features, normalised to 0-100.
- **Triage score:** if a control fired, `{cfg['rule_weight']:.0%} x rule severity + {1 - cfg['rule_weight']:.0%} x ML score`;
  otherwise `{cfg['ml_only_weight']:.0%} x ML score` (ML-only escalation).
- **Tiers:** Critical >= {cfg['critical_threshold']:.0f}, High >= {cfg['high_threshold']:.0f},
  Medium >= {cfg['medium_threshold']:.0f}, otherwise Low.
"""
        )

# --------------------------------------------------------------------------- #
# Tab 2 - Audit exception queue
# --------------------------------------------------------------------------- #
with tab_queue:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        tier_counts = view["risk_tier"].value_counts().reindex(TIER_ORDER, fill_value=0)
        st.markdown(
            f"**{len(view):,} exceptions** match the current filters, sorted by triage score: "
            + "  ·  ".join(f"{t} **{n:,}**" for t, n in tier_counts.items() if t in tiers)
        )
    show_gt = top_r.checkbox("Show ground truth", value=False,
                             help="Synthetic label for validation; not available in production.")

    cols = QUEUE_COLUMNS + (["ground_truth_anomaly", "anomaly_type"] if show_gt else [])
    queue_df = view[cols].copy()
    queue_df["risk_tier"] = queue_df["risk_tier"].astype(str)
    queue_df["rules_triggered"] = queue_df["rules_triggered"].replace("", "-")

    st.dataframe(
        queue_df, hide_index=True, height=560,
        column_config={
            "txn_id": "Txn ID",
            "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
            "account_id": "Account",
            "amount": st.column_config.NumberColumn("Amount", format="dollar"),
            "merchant_category": "Merchant category",
            "channel": "Channel",
            "country": "Country",
            "rules_triggered": "Rules triggered",
            "ml_anomaly_score": st.column_config.NumberColumn("ML score", format="%.0f"),
            "triage_score": st.column_config.ProgressColumn(
                "Triage score", min_value=0, max_value=100, format="%.0f"),
            "risk_tier": "Risk tier",
            "audit_reason": st.column_config.TextColumn("Audit rationale", width="large"),
            "ground_truth_anomaly": st.column_config.CheckboxColumn("Ground truth"),
            "anomaly_type": "Injected type",
        },
    )

    st.download_button(
        "Download exception queue (CSV)",
        data=queue_df.to_csv(index=False).encode("utf-8"),
        file_name="audit_exception_queue.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
        disabled=queue_df.empty,
    )
