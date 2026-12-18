"""
Executive Audit Console - Bank Transaction Anomaly & Control-Testing Engine.

    streamlit run app.py

Reads the artefacts produced by `./run.sh` (or `python -m src.pipeline`):
    data/scored_transactions.parquet
    data/metrics.json
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src import llm, model, rules, schema
from src import query_engine as Q
from src import simulate as S
from src.pipeline import score_dataframe
from ui import charts, state, theme
from ui import components as C
from ui.filters import ML_ONLY, RULE_FILTERS, Filters, apply_filters

st.set_page_config(
    page_title="Control-Testing Console",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

log = logging.getLogger("control_console")
DATA_DIR = Path(__file__).resolve().parent / "data"
SCORED_PATH = DATA_DIR / "scored_transactions.parquet"
METRICS_PATH = DATA_DIR / "metrics.json"
REQUIRED_COLUMNS = {"txn_id", "account_id", "timestamp", "amount", "risk_tier", "triage_score",
                    "ml_anomaly_score", "ml_flag", "rule_flag", "is_exception", "audit_reason",
                    "priority_flag", "rules_triggered", *RULE_FILTERS.values()}
PERSIST_KEYS = ["selected_txns", "deep_account", "deep_txn", "pulse_freq", "upload", "use_upload",
                "scenarios", "inv_prompt"]


class DataUnavailable(Exception):
    """Pipeline outputs are missing, stale or unreadable."""


# --------------------------------------------------------------------------- #
# Bootstrap: session restore, theme, styles
# --------------------------------------------------------------------------- #
state.restore_session(PERSIST_KEYS)
MODE = state.active_mode()
P = theme.palette(MODE)
st.markdown(theme.css(P), unsafe_allow_html=True)
st.markdown("<style>.st-key-theme_bridge{display:none}</style>", unsafe_allow_html=True)
with st.container(key="theme_bridge"):
    state.theme_bridge(st.session_state.pop("theme_target", None))


def guarded(name: str):
    """Decorator: render a section, converting any exception into a friendly message."""
    def wrap(fn):
        def inner(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception:  # never leak a traceback to the viewer
                log.exception("Section %s failed", name)
                st.error(f"The **{name}** panel could not be rendered with the current data or filters. "
                         "Adjust the filters or re-run the pipeline.", icon=":material/error:")
        return inner
    return wrap


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading scored transactions...")
def load_demo(scored_mtime: float, metrics_mtime: float) -> tuple[pd.DataFrame, dict]:
    """Cache keyed on file modification times so a pipeline re-run refreshes the console."""
    try:
        df = pd.read_parquet(SCORED_PATH)
        metrics = model.load_metrics(METRICS_PATH)
    except Exception as exc:
        raise DataUnavailable(str(exc)) from exc
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing or "comparison" not in metrics or "queue" not in metrics:
        raise DataUnavailable(f"outputs are from an older version (missing {sorted(missing)[:4]})")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["risk_tier"] = df["risk_tier"].astype(str)
    return df, metrics


def active_dataset() -> dict:
    upload = st.session_state.get("upload")
    if upload and st.session_state.get("use_upload"):
        return upload
    if not SCORED_PATH.exists() or not METRICS_PATH.exists():
        raise DataUnavailable("no pipeline outputs found")
    df, metrics = load_demo(SCORED_PATH.stat().st_mtime, METRICS_PATH.stat().st_mtime)
    return {"df": df, "metrics": metrics, "label": "Synthetic demo ledger", "source": "demo"}


def render_header(subtitle: str, pills: list[tuple[str, str]]) -> None:
    with st.container(key="app_header"):
        st.markdown(C.header("Transaction Control-Testing Console", subtitle, pills),
                    unsafe_allow_html=True)


try:
    DATA = active_dataset()
except DataUnavailable as exc:
    if st.session_state.get("upload"):
        st.session_state["use_upload"] = True
        st.rerun()
    render_header("Automated control testing · DuckDB SQL controls + Isolation Forest triage",
                  [("No data", "")])
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(C.empty_state("No scored transactions are available yet."), unsafe_allow_html=True)
    st.info(f"Pipeline outputs could not be loaded ({exc}). Build them from the project root:",
            icon=":material/info:")
    st.code("python run_app.py        # one command: setup + pipeline + dashboard\n"
            "./run.sh                 # pipeline + tests + summary\n"
            "python -m src.pipeline   # pipeline only", language="bash")
    st.stop()

DF: pd.DataFrame = DATA["df"]
METRICS: dict = DATA["metrics"]
HAS_LABELS = bool(METRICS.get("has_labels", "ground_truth_anomaly" in DF.columns))
COMP = {r["approach"]: r for r in METRICS["comparison"]}
QUEUE = METRICS["queue"]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("#### :material/tune: Controls")
    dark = st.toggle("Dark mode", value=(MODE == "dark"), help="Switch the console theme.")
    if dark != (MODE == "dark"):
        st.session_state["theme_target"] = "dark" if dark else "light"
        state.persist_session(PERSIST_KEYS)
        st.rerun()

    st.markdown("##### Filters")
    tiers = st.multiselect("Risk tier", theme.TIER_ORDER, default=["Critical", "High", "Medium"],
                           key="f_tiers")
    rules_sel = st.multiselect("Control rule triggered", [*RULE_FILTERS, ML_ONLY], key="f_rules",
                               help="Empty = all exceptions. Multiple selections match ANY.")
    min_score = st.slider("Minimum triage score", 0, 100, 0, step=5, key="f_min")
    foreign_only = st.toggle("Foreign transactions only", key="f_foreign")
    account_q = st.text_input("Account ID search", placeholder="e.g. ACC00563", key="f_acct")

    def _reset_filters() -> None:
        for k in ("f_tiers", "f_rules", "f_min", "f_foreign", "f_acct"):
            st.session_state.pop(k, None)
        st.session_state.pop("selected_txns", None)

    st.button("Reset filters", icon=":material/restart_alt:", on_click=_reset_filters,
              width="stretch")
    st.divider()
    ds = METRICS["dataset"]
    st.caption(f"**{DATA['label']}**  \n{ds['transactions']:,} transactions · {ds['accounts']:,} accounts  \n"
               f"{ds['start']} → {ds['end']}  \nScored {METRICS.get('generated_at', 'n/a')}")

FILTERS = Filters(tiers=tiers, rules=rules_sel, min_score=float(min_score),
                  foreign_only=foreign_only, account_query=account_q)
VIEW = apply_filters(DF, FILTERS)


# --------------------------------------------------------------------------- #
# Header + KPI bento
# --------------------------------------------------------------------------- #
render_header(
    "Automated control testing · DuckDB SQL controls + Isolation Forest risk triage",
    [("Pipeline healthy", "live"),
     (("Uploaded · " if DATA["source"] == "upload" else "") + DATA["label"], "accent"),
     (f"{ds['start']} → {ds['end']}", ""), ("Labels: yes" if HAS_LABELS else "Labels: none", "")],
)


def kpis() -> list[C.Kpi]:
    rules_m, tri_m = COMP["Static SQL Rules"], COMP["Combined Triage"]
    priority_now = int(VIEW["risk_tier"].isin(["Critical", "High"]).sum())
    cards = [
        C.Kpi("Total transactions", f"{len(DF):,}", f"{ds['accounts']:,} accounts tested",
              accent=P.accent),
        C.Kpi("Flagged exceptions", f"{len(VIEW):,}",
              f"{len(VIEW) / max(len(DF), 1):.1%} of population · filtered", accent=P.tiers["Medium"]),
        C.Kpi("Critical / High queue", f"{priority_now:,}",
              f"of {QUEUE['triage_priority_queue']:,} total priority cases",
              delta=f"{QUEUE['static_rules_queue'] - QUEUE['triage_priority_queue']:,} fewer vs rules",
              direction="up" if QUEUE["queue_reduction_pct"] > 0 else "down", accent=P.tiers["Critical"]),
    ]
    if HAS_LABELS:
        dp = (tri_m["precision"] - rules_m["precision"]) * 100
        cards.append(C.Kpi("Precision · Recall · F1",
                           f"{tri_m['precision']:.2f} · {tri_m['recall']:.2f} · {tri_m['f1']:.2f}",
                           "combined triage vs ground truth", delta=f"{dp:+.1f} pts precision",
                           direction="up" if dp >= 0 else "down", accent=P.series[2]))
    else:
        cards.append(C.Kpi("Precision · Recall · F1", "n/a", "no ground-truth labels in dataset",
                           accent=P.neutral))
    cards += [
        C.Kpi("Queue reduction", f"{QUEUE['queue_reduction_pct']:.1f}", "vs static rule alerts",
              unit="%", delta=f"{QUEUE['static_rules_queue']:,} → {QUEUE['triage_priority_queue']:,}",
              direction="up" if QUEUE["queue_reduction_pct"] > 0 else "down", accent=P.tiers["Low"]),
        C.Kpi("Analyst hours saved", f"{QUEUE['analyst_hours_saved']:.1f}",
              f"per cycle @ {QUEUE['minutes_per_case']} min/case", unit="h",
              delta=f"~{QUEUE['analyst_hours_saved_annualized']:,.0f} h / yr",
              direction="up" if QUEUE["analyst_hours_saved"] > 0 else "down", accent=P.tiers["High"]),
    ]
    return cards


st.markdown(C.kpi_bento(kpis()), unsafe_allow_html=True)
if FILTERS.active_labels():
    st.markdown(C.chips(FILTERS.active_labels(), cls=""), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_overview, tab_investigate, tab_queue, tab_deep, tab_whatif, tab_upload = st.tabs([
    ":material/monitoring: Executive Overview",
    ":material/manage_search: Investigate",
    ":material/fact_check: Exception Queue",
    ":material/person_search: Account Deep-Dive",
    ":material/science: What-If Simulator",
    ":material/upload_file: Score Your Data",
])


def _selected_ids() -> set[str]:
    return set(st.session_state.get("selected_txns") or [])


@guarded("Executive Overview")
def render_overview() -> None:
    if VIEW.empty:
        st.markdown(C.empty_state("No exceptions match the current filters. "
                                  "Relax a filter or press Reset filters."), unsafe_allow_html=True)
    else:
        left, right = st.columns([7, 3], gap="medium")
        with left, st.container(border=True):
            st.markdown(C.panel_title("Amount vs ML anomaly score",
                                      "Lasso, box or click points to select · hover for the audit card"),
                        unsafe_allow_html=True)
            fig = charts.scatter_amount_vs_ml(VIEW, P, highlight=_selected_ids() or None)
            event = st.plotly_chart(fig, key="scatter", on_select="rerun",
                                    selection_mode=("points", "box", "lasso"),
                                    config={"displaylogo": False})
            picked = [pt["customdata"][0] for pt in (event.selection.points if event else [])
                      if pt.get("customdata")]
            if picked != st.session_state.get("_last_pick"):
                st.session_state["_last_pick"] = picked
                st.session_state["selected_txns"] = picked
                if picked:
                    first = VIEW[VIEW["txn_id"] == picked[0]]
                    if not first.empty:
                        st.session_state["deep_account"] = first.iloc[0]["account_id"]
                        st.session_state["deep_txn"] = picked[0]
        with right, st.container(border=True):
            render_selection_panel()

        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(border=True):
            st.markdown(C.panel_title("Control rule breakdown",
                                      "Exceptions per control · confirmed vs false positive"
                                      if HAS_LABELS else "Exceptions per control"),
                        unsafe_allow_html=True)
            st.plotly_chart(charts.rule_breakdown(VIEW, P), config={"displaylogo": False})
        with c2, st.container(border=True):
            st.markdown(C.panel_title("Control overlap matrix",
                                      "How often controls, the ML flag and ground truth co-fire"),
                        unsafe_allow_html=True)
            st.plotly_chart(charts.rule_overlap_heatmap(VIEW, P), config={"displaylogo": False})

    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        top_l.markdown(C.panel_title("Anomaly pulse",
                                     "Exception volume over time with rolling structuring spikes"),
                       unsafe_allow_html=True)
        freq = top_r.segmented_control("Granularity", ["Daily", "Hourly"], key="pulse_freq",
                                       default="Daily", label_visibility="collapsed")
        if VIEW.empty:
            st.markdown(C.empty_state("No exceptions in the current view."), unsafe_allow_html=True)
        else:
            st.plotly_chart(charts.anomaly_pulse(VIEW, P, "h" if freq == "Hourly" else "D"),
                            config={"displaylogo": False})

    render_benchmark()


def render_selection_panel() -> None:
    sel = _selected_ids()
    st.markdown(C.panel_title("Selection", "Synced with the queue and deep-dive"),
                unsafe_allow_html=True)
    if not sel:
        counts = VIEW["risk_tier"].value_counts().reindex(theme.TIER_ORDER, fill_value=0)
        st.markdown("".join(f"<div style='display:flex;justify-content:space-between;margin:6px 0'>"
                            f"{C.tier_badge(t)}<b>{n:,}</b></div>" for t, n in counts.items() if n),
                    unsafe_allow_html=True)
        st.caption("Select points on the scatter to inspect them here, filter the exception queue, "
                   "and open the account deep-dive.")
        return
    s = VIEW[VIEW["txn_id"].isin(sel)]
    st.metric("Selected transactions", f"{len(s):,}")
    st.markdown(f"**${s['amount'].sum():,.0f}** across **{s['account_id'].nunique():,}** accounts  \n"
                f"Mean triage **{s['triage_score'].mean():.0f}** · "
                f"{int(s['risk_tier'].isin(['Critical', 'High']).sum()):,} priority")
    if HAS_LABELS:
        st.markdown(f"Ground truth: **{int(s['ground_truth_anomaly'].sum()):,}** confirmed anomalies")
    top = s.nlargest(6, "triage_score")[["txn_id", "account_id", "triage_score"]]
    st.dataframe(top, hide_index=True, height=240, column_config={
        "txn_id": "Txn", "account_id": "Account",
        "triage_score": st.column_config.ProgressColumn("Triage", min_value=0, max_value=100, format="%.0f")})
    if st.button("Clear selection", icon=":material/deselect:", width="stretch"):
        st.session_state["selected_txns"] = []
        st.rerun()


def render_benchmark() -> None:
    with st.container(border=True):
        st.markdown(C.panel_title("Model benchmark",
                                  "Static rules vs Isolation Forest vs combined triage · full population"),
                    unsafe_allow_html=True)
        st.plotly_chart(charts.benchmark_chart(METRICS, P), config={"displaylogo": False})
        comp = pd.DataFrame(METRICS["comparison"]).rename(columns={
            "approach": "Approach", "precision": "Precision", "recall": "Recall", "f1": "F1",
            "flagged": "Cases flagged", "true_positives": "True positives", "false_positives": "False positives"})
        a, b = st.columns([3, 2], gap="medium")
        with a:
            st.dataframe(comp, hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="%.3f") for c in ("Precision", "Recall", "F1")} | {
                c: st.column_config.NumberColumn(format="localized")
                for c in ("Cases flagged", "True positives", "False positives")})
        with b:
            by_type = METRICS.get("recall_by_anomaly_type") or {}
            if by_type:
                t = pd.DataFrame(by_type).T.reset_index()
                t.columns = ["Anomaly type", "n", "Rules", "IForest", "Triage"]
                t["Anomaly type"] = t["Anomaly type"].str.replace("_", " ").str.title()
                pct = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
                st.dataframe(t, hide_index=True, column_config={
                    "n": st.column_config.NumberColumn(format="%d"), "Rules": pct, "IForest": pct, "Triage": pct})
            else:
                st.caption("Recall by anomaly type requires ground-truth labels.")
        with st.expander("How the triage score works"):
            cfg = METRICS["config"]
            st.markdown(
                f"- **SQL controls (DuckDB window functions):** velocity (4+ txns / 10 min), amount outlier "
                f"(> 3x trailing 30-day average, ≥ 5 prior txns), structuring (3+ txns in [$9,000, $10,000) / 24h).\n"
                f"- **Rule severity (0-100)** scales with breach magnitude.\n"
                f"- **Isolation Forest:** contamination={cfg['contamination']}, {cfg['n_estimators']} trees, "
                f"seed={cfg['random_state']}, {len(cfg['features'])} behavioural features → 0-100.\n"
                f"- **Triage:** control fired → `{cfg['rule_weight']:.0%} × severity + "
                f"{1 - cfg['rule_weight']:.0%} × ML`; otherwise `{cfg['ml_only_weight']:.0%} × ML`.\n"
                f"- **Tiers:** Critical ≥ {cfg['critical_threshold']:.0f} · High ≥ {cfg['high_threshold']:.0f} · "
                f"Medium ≥ {cfg['medium_threshold']:.0f} · Low otherwise.")


QUEUE_COLUMNS = ["txn_id", "risk_tier", "triage_score", "account_id", "amount", "rules_triggered",
                 "audit_reason", "ml_anomaly_score", "timestamp", "merchant_category", "channel", "country"]


@guarded("Exception Queue")
def render_queue() -> None:
    sel = _selected_ids()
    c1, c2, c3 = st.columns([3, 2, 1.2], vertical_alignment="bottom")
    text_q = c1.text_input("Search audit rationale", placeholder="e.g. structuring, KY, off-hours",
                           key="q_text")
    only_sel = c2.toggle(f"Only scatter selection ({len(sel):,})", value=bool(sel), disabled=not sel,
                         key="q_only_sel")
    show_gt = c3.toggle("Ground truth", value=False, disabled=not HAS_LABELS, key="q_gt",
                        help="Synthetic validation label; not available in production.")
    q = VIEW
    if only_sel and sel:
        q = q[q["txn_id"].isin(sel)]
    if text_q.strip():
        q = q[q["audit_reason"].str.contains(text_q.strip(), case=False, regex=False)]

    counts = q["risk_tier"].value_counts().reindex(theme.TIER_ORDER, fill_value=0)
    st.markdown(f"<div class='chips'><span class='pill accent'>{len(q):,} exceptions</span>"
                + "".join(f"<span style='margin-right:6px'>{C.tier_badge(t)} {n:,}</span>"
                          for t, n in counts.items() if n) + "</div>", unsafe_allow_html=True)
    if q.empty:
        st.markdown(C.empty_state("No exceptions match. Clear the search or relax the sidebar filters."),
                    unsafe_allow_html=True)
        return
    cols = QUEUE_COLUMNS + (["ground_truth_anomaly", "anomaly_type"] if show_gt else [])
    table = q[cols].copy()
    table["risk_tier"] = table["risk_tier"].map(lambda t: f"{theme.TIER_GLYPHS.get(t, '')} {t}")
    table["rules_triggered"] = table["rules_triggered"].replace("", "-")
    event = st.dataframe(
        table, hide_index=True, height=560, on_select="rerun", selection_mode="single-row", key="queue_df",
        column_config={
            "txn_id": "Txn ID",
            "risk_tier": st.column_config.TextColumn("Tier", width="small"),
            "triage_score": st.column_config.ProgressColumn("Triage", min_value=0, max_value=100, format="%.0f"),
            "account_id": "Account",
            "amount": st.column_config.NumberColumn("Amount", format="dollar"),
            "rules_triggered": "Controls",
            "audit_reason": st.column_config.TextColumn("Audit rationale", width="large"),
            "ml_anomaly_score": st.column_config.NumberColumn("ML", format="%.0f"),
            "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
            "merchant_category": "Merchant", "channel": "Channel", "country": "Country",
            "ground_truth_anomaly": st.column_config.CheckboxColumn("Ground truth"),
            "anomaly_type": "Injected type",
        })
    rows = event.selection.rows if event else []
    if rows:
        r = q.iloc[rows[0]]
        st.session_state["deep_account"], st.session_state["deep_txn"] = r["account_id"], r["txn_id"]
        st.success(f"{r['txn_id']} selected - open **Account Deep-Dive** for {r['account_id']}.",
                   icon=":material/person_search:")
    st.download_button("Download exception queue (CSV)", q[cols].to_csv(index=False).encode("utf-8"),
                       file_name="audit_exception_queue.csv", mime="text/csv", type="primary",
                       icon=":material/download:")


@guarded("Account Deep-Dive")
def render_deep_dive() -> None:
    ranked = (DF[DF["is_exception"] == 1].groupby("account_id")["triage_score"].max()
              .sort_values(ascending=False))
    accounts = list(dict.fromkeys(list(ranked.index) + sorted(DF["account_id"].unique())))
    default = st.session_state.get("deep_account")
    if default not in accounts:
        default = accounts[0] if accounts else None
    if default is None:
        st.markdown(C.empty_state("No accounts available."), unsafe_allow_html=True)
        return
    acct_id = st.selectbox("Account", accounts, index=accounts.index(default), key="deep_select",
                           help="Pre-filled from your scatter or queue selection; ranked by peak triage.")
    st.session_state["deep_account"] = acct_id
    acct = DF[DF["account_id"] == acct_id].sort_values("timestamp")

    exc = acct[acct["is_exception"] == 1]
    mini = [
        C.Kpi("Transactions", f"{len(acct):,}", f"{acct['timestamp'].min():%b %d} → {acct['timestamp'].max():%b %d}",
              accent=P.accent),
        C.Kpi("Exceptions", f"{len(exc):,}", f"{len(exc) / max(len(acct), 1):.0%} of activity",
              accent=P.tiers["Medium"]),
        C.Kpi("Priority cases", f"{int(acct['priority_flag'].sum()):,}", "Critical + High",
              accent=P.tiers["Critical"]),
        C.Kpi("Peak triage", f"{acct['triage_score'].max():.0f}", "of 100", accent=P.tiers["High"]),
        C.Kpi("Total volume", f"${acct['amount'].sum():,.0f}", f"median ${acct['amount'].median():,.0f}",
              accent=P.tiers["Low"]),
        C.Kpi("Foreign share", f"{acct['is_foreign'].mean():.0%}",
              f"{acct['country'].nunique()} countries · {acct['channel'].nunique()} channels", accent=P.neutral),
    ]
    st.markdown(C.kpi_bento(mini), unsafe_allow_html=True)

    txn_options = (exc if not exc.empty else acct).sort_values("triage_score", ascending=False)["txn_id"].tolist()
    chosen = st.session_state.get("deep_txn")
    if chosen not in txn_options:
        chosen = txn_options[0]

    left, right = st.columns([3, 2], gap="medium")
    with right, st.container(border=True):
        st.markdown(C.panel_title("Transaction under review"), unsafe_allow_html=True)

        def _label(t: str) -> str:
            r = acct[acct["txn_id"] == t].iloc[0]
            return f"{t} · {r['risk_tier']} {r['triage_score']:.0f} · ${r['amount']:,.2f}"

        txn_id = st.selectbox("Transaction", txn_options, index=txn_options.index(chosen),
                              key="deep_txn_select", format_func=_label)
        st.session_state["deep_txn"] = txn_id
        row = acct[acct["txn_id"] == txn_id].iloc[0]
        st.markdown(f"{C.tier_badge(row['risk_tier'])} &nbsp; triage **{row['triage_score']:.0f}** · "
                    f"ML **{row['ml_anomaly_score']:.0f}** · rule severity **{row['rule_severity']:.0f}**",
                    unsafe_allow_html=True)
        st.markdown(C.chips([r.strip() for r in str(row["rules_triggered"]).split(";") if r.strip()]
                            or ["No static control fired"]), unsafe_allow_html=True)
        st.markdown(C.reason_box(row["audit_reason"] or "Within expected behaviour - no exception raised."),
                    unsafe_allow_html=True)
    with left, st.container(border=True):
        st.markdown(C.panel_title("Transaction timeline", "Marker size = triage score · shape + colour = tier"),
                    unsafe_allow_html=True)
        st.plotly_chart(charts.account_timeline(acct, P, txn_id), config={"displaylogo": False})

    with st.container(border=True):
        st.markdown(C.panel_title("Behavioural signal profile",
                                  "How unusual each feature is for this transaction vs the whole population "
                                  "(percentile; the Isolation Forest itself is not additive)"),
                    unsafe_allow_html=True)
        st.plotly_chart(charts.feature_signal_bar(charts.feature_signals(row, DF), P),
                        config={"displaylogo": False})

    with st.expander(f"All {len(acct):,} transactions for {acct_id}"):
        st.dataframe(acct[["txn_id", "timestamp", "amount", "channel", "country", "risk_tier", "triage_score",
                           "rules_triggered"]].sort_values("timestamp", ascending=False), hide_index=True,
                     column_config={"amount": st.column_config.NumberColumn(format="dollar"),
                                    "triage_score": st.column_config.ProgressColumn(
                                        "Triage", min_value=0, max_value=100, format="%.0f")})


# --------------------------------------------------------------------------- #
# Investigate: prompt-driven queries
# --------------------------------------------------------------------------- #
def _dataset_key() -> str:
    return f"{DATA['source']}|{DATA['label']}|{METRICS.get('generated_at')}|{len(DF)}"


@st.cache_data(show_spinner=False, max_entries=256)
def _interpret(prompt: str, llm_on: bool) -> llm.Interpretation:
    """Cached so the optional LLM endpoint is called once per distinct prompt."""
    return llm.interpret(prompt, use_llm=llm_on)


def _use_example() -> None:
    chip = st.session_state.get("inv_chip")
    if chip:
        st.session_state["inv_prompt"] = chip


def _tier_style(tier: str) -> str:
    t = str(tier).split(" ")[-1]
    return f"color: {P.tiers[t]}; font-weight: 650" if t in P.tiers else ""


@guarded("Investigate")
def render_investigate() -> None:
    engine = "LLM-assisted, validated by the deterministic schema" if llm.llm_enabled() \
        else "deterministic parser · no API key required"
    st.markdown(C.panel_title("Ask the ledger", f"Plain-English investigations compile to validated DuckDB SQL · {engine}"),
                unsafe_allow_html=True)
    with st.form("inv_form", border=False):
        c1, c2 = st.columns([6, 1], vertical_alignment="bottom")
        c1.text_input("Investigation prompt", key="inv_prompt", max_chars=llm.MAX_PROMPT_CHARS,
                      placeholder="e.g. show critical structuring above $9k", label_visibility="collapsed")
        c2.form_submit_button("Run", icon=":material/search:", type="primary", width="stretch")
    st.pills("Examples", Q.EXAMPLE_PROMPTS, key="inv_chip", on_change=_use_example,
             label_visibility="collapsed")

    prompt = (st.session_state.get("inv_prompt") or "").strip()
    if not prompt:
        st.markdown(C.empty_state("Ask a question in plain English or pick an example. Results become live "
                                  "filters, an executive summary and the exact SQL that ran."),
                    unsafe_allow_html=True)
        return

    interp = _interpret(prompt, llm.llm_enabled())
    result = Q.run_query(DF, interp.spec)
    source = "LLM" if interp.source == "llm" else "Deterministic parser"
    filters = Q.describe_spec(result.spec) or ["No filters recognised - showing the full ledger"]
    st.markdown(C.chips([f"Interpreter: {source}"], cls="accent") + C.chips(filters, cls=""),
                unsafe_allow_html=True)
    st.markdown(C.callout("Executive summary", result.summary), unsafe_allow_html=True)

    if result.kind == "filter" and not result.frame.empty:
        render_filter_result(result)
    elif result.kind == "top_accounts" and not result.frame.empty:
        render_accounts_result(result)
    elif result.kind == "compare" and not result.frame.empty:
        render_compare_result(result)

    with st.expander("Executed SQL (DuckDB)", expanded=False, icon=":material/code:"):
        st.code(result.sql, language="sql")
        st.caption(interp.detail + " The prompt is never executed as SQL: it is parsed into a whitelisted "
                   "spec and compiled with escaped literals.")


def render_filter_result(result: Q.QueryResult) -> None:
    frame = result.frame
    ids = set(result.matched_txn_ids)
    left, right = st.columns([7, 3], gap="medium")
    with left, st.container(border=True):
        st.markdown(C.panel_title("Matches in context", "Matching transactions highlighted against all exceptions"),
                    unsafe_allow_html=True)
        context = pd.concat([DF[DF["is_exception"] == 1], DF[DF["txn_id"].isin(ids)]]).drop_duplicates("txn_id")
        st.plotly_chart(charts.scatter_amount_vs_ml(context, P, highlight=ids), key="inv_scatter",
                        config={"displaylogo": False})
    with right, st.container(border=True):
        st.markdown(C.panel_title("Result profile"), unsafe_allow_html=True)
        counts = frame["risk_tier"].astype(str).value_counts().reindex(theme.TIER_ORDER, fill_value=0)
        st.markdown("".join(f"<div style='display:flex;justify-content:space-between;margin:6px 0'>"
                            f"{C.tier_badge(t)}<b>{n:,}</b></div>" for t, n in counts.items() if n),
                    unsafe_allow_html=True)
        st.metric("Exposure", f"${frame['amount'].sum():,.0f}")
        st.caption(f"{frame['account_id'].nunique():,} accounts · mean triage {frame['triage_score'].mean():.0f}")
        if st.button(f"Send {len(ids):,} matches to the queue", icon=":material/playlist_add_check:",
                     width="stretch", type="primary"):
            st.session_state["selected_txns"] = list(result.matched_txn_ids)
            st.session_state["_last_pick"] = None
            st.toast("Matches selected - open the Exception Queue tab.", icon=":material/check:")
        top = frame.iloc[0]
        if st.button(f"Deep-dive {top['account_id']}", icon=":material/person_search:", width="stretch"):
            st.session_state["deep_account"], st.session_state["deep_txn"] = top["account_id"], top["txn_id"]
            st.toast(f"{top['account_id']} loaded - open the Account Deep-Dive tab.", icon=":material/check:")

    cols = [c for c in QUEUE_COLUMNS if c in frame.columns]
    shown = frame[cols].head(1000).copy()
    shown["risk_tier"] = shown["risk_tier"].astype(str).map(lambda t: f"{theme.TIER_GLYPHS.get(t, '')} {t}")
    st.dataframe(shown.style.map(_tier_style, subset=["risk_tier"]), hide_index=True, height=420,
                 column_config={
                     "txn_id": "Txn ID", "risk_tier": "Tier", "account_id": "Account",
                     "triage_score": st.column_config.ProgressColumn("Triage", min_value=0, max_value=100, format="%.0f"),
                     "amount": st.column_config.NumberColumn("Amount", format="dollar"),
                     "rules_triggered": "Controls",
                     "audit_reason": st.column_config.TextColumn("Audit rationale", width="large"),
                     "ml_anomaly_score": st.column_config.NumberColumn("ML", format="%.0f"),
                     "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm")})
    if len(frame) > 1000:
        st.caption(f"Showing the top 1,000 of {len(frame):,} matches by triage score; download for the full set.")
    st.download_button("Download matches (CSV)", frame.to_csv(index=False).encode("utf-8"),
                       file_name="investigation_matches.csv", mime="text/csv", icon=":material/download:")


ACCOUNT_METRIC_COLUMNS = {"velocity": "velocity_spikes", "structuring": "structuring_hits",
                          "amount_outlier": "amount_outliers", "exceptions": "exceptions",
                          "priority": "priority_cases", "triage": "max_triage", "amount": "total_amount"}


def render_accounts_result(result: Q.QueryResult) -> None:
    frame = result.frame
    col = ACCOUNT_METRIC_COLUMNS.get(result.spec.rank_by, "exceptions")
    label = Q.RANK_METRICS[result.spec.rank_by][1]
    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(border=True):
        st.markdown(C.panel_title(f"Top accounts by {label}"), unsafe_allow_html=True)
        st.plotly_chart(charts.top_accounts_bar(frame, col, label.capitalize(), P), config={"displaylogo": False})
    with right, st.container(border=True):
        st.markdown(C.panel_title("Accounts", "Open one in the deep-dive"), unsafe_allow_html=True)
        st.dataframe(frame, hide_index=True, height=360, column_config={
            "account_id": "Account", "max_triage": st.column_config.ProgressColumn(
                "Peak triage", min_value=0, max_value=100, format="%.0f"),
            "total_amount": st.column_config.NumberColumn("Volume", format="dollar")})
        pick = st.selectbox("Account", frame["account_id"].tolist(), key="inv_acct_pick")
        if st.button("Open in Account Deep-Dive", icon=":material/person_search:", width="stretch"):
            st.session_state["deep_account"] = pick
            st.session_state.pop("deep_txn", None)
            st.toast(f"{pick} loaded - open the Account Deep-Dive tab.", icon=":material/check:")


def render_compare_result(result: Q.QueryResult) -> None:
    frame = result.frame.copy()
    if "precision" in frame and "recall" in frame:
        pr = frame["precision"].astype(float), frame["recall"].astype(float)
        frame["f1"] = (2 * pr[0] * pr[1] / (pr[0] + pr[1])).where((pr[0] + pr[1]) > 0)
    else:
        frame["precision"] = frame["recall"] = frame["f1"] = None
    with st.container(border=True):
        st.markdown(C.panel_title("Rules vs ML vs combined triage", "Recomputed live for the prompt's scope"),
                    unsafe_allow_html=True)
        records = frame.astype(object).where(frame.notna(), None).to_dict("records")
        st.plotly_chart(charts.benchmark_chart({"comparison": records}, P), key="inv_bench",
                        config={"displaylogo": False})
        st.dataframe(frame, hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ("precision", "recall", "f1")})


# --------------------------------------------------------------------------- #
# What-if simulator
# --------------------------------------------------------------------------- #
WHATIF_DEFAULTS = {"w_rule": 0.70, "w_cont": 0.025, "w_high": 65, "w_crit": 85, "w_band": (9000, 10000),
                   "w_mpc": 5}


@st.cache_data(show_spinner="Re-running SQL controls for the new structuring band...", max_entries=12)
def _controls_for_band(dataset_key: str, low: float, high: float, _df: pd.DataFrame) -> pd.DataFrame:
    return S.rerun_controls(_df, rules.RuleConfig(structuring_low=low, structuring_high=high))


@st.cache_data(show_spinner=False, max_entries=8)
def _baseline_row(dataset_key: str, _df: pd.DataFrame) -> dict:
    return S.simulate(_df, S.Scenario(name="Baseline (production)")).row()


def _reset_levers() -> None:
    for k, v in WHATIF_DEFAULTS.items():
        st.session_state[k] = v


def _delta(now, base, fmt: str, good_when_lower: bool = False) -> tuple[str | None, str]:
    if now is None or base is None or now == base:
        return (None, "flat") if now is None or base is None else ("no change", "flat")
    diff = now - base
    better = diff < 0 if good_when_lower else diff > 0
    return format(diff, fmt), "up" if better else "down"


@guarded("What-If Simulator")
def render_whatif() -> None:
    if "ml_raw_score" not in DF.columns:
        st.info("These outputs predate the simulator - re-run `python -m src.pipeline`.", icon=":material/info:")
        return
    for k, v in WHATIF_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.markdown(C.panel_title("What-if triage simulator",
                              "Move a policy lever and tiers, queue size, precision/recall and analyst hours "
                              "recompute instantly. The Isolation Forest is re-thresholded on its stored scores, "
                              "never refit."), unsafe_allow_html=True)
    ctl, out = st.columns([1, 2.6], gap="medium")
    with ctl, st.container(border=True):
        st.markdown("**Policy levers**")
        rw = st.slider("Rule weight when a control fires", 0.0, 1.0, step=0.05, key="w_rule",
                       help="Share of the triage score taken from rule severity; the rest is the ML score.")
        cont = st.slider("Isolation Forest contamination", 0.005, 0.150, step=0.005, key="w_cont", format="%.3f",
                         help="Share of transactions the IF flags. Changes the IF benchmark and the exception set.")
        high = st.slider("High-tier cut-off", 40, 95, key="w_high")
        crit = st.slider("Critical-tier cut-off", 40, 100, key="w_crit")
        band = st.slider("Structuring band ($)", 5000, 10000, step=250, key="w_band",
                         help="Deposits in [low, high) count toward the 24h structuring control.")
        mpc = st.slider("Analyst minutes per case", 1, 30, key="w_mpc")
        st.button("Reset to production", icon=":material/restart_alt:", on_click=_reset_levers, width="stretch")

    notes = []
    if crit < high:
        notes.append(f"Critical cut-off raised to the High cut-off ({high}).")
        crit = high
    if band[0] >= band[1]:
        with out:
            st.warning("The structuring band needs a lower bound below its upper bound.", icon=":material/warning:")
        return

    key = _dataset_key()
    scen = S.Scenario(name="Current", rule_weight=float(rw), contamination=float(cont),
                      high_threshold=float(high), critical_threshold=float(crit),
                      medium_threshold=min(40.0, float(high)), structuring_low=float(band[0]),
                      structuring_high=float(band[1]), minutes_per_case=int(mpc))
    override = _controls_for_band(key, scen.structuring_low, scen.structuring_high, DF) if scen.band_changed() else None
    res = S.simulate(DF, scen, ruled_override=override)
    base = _baseline_row(key, DF)
    now = res.row()

    with out:
        q_d, q_dir = _delta(now["Priority queue"], base["Priority queue"], "+,", good_when_lower=True)
        h_d, h_dir = _delta(now["Hours saved"], base["Hours saved"], "+.1f")
        cards = [C.Kpi("Priority queue", f"{now['Priority queue']:,}", "Critical + High cases",
                       delta=q_d, direction=q_dir, accent=P.tiers["Critical"])]
        for label, k in (("Triage precision", "Triage precision"), ("Triage recall", "Triage recall"),
                         ("Triage F1", "Triage F1")):
            if now[k] is None:
                cards.append(C.Kpi(label, "n/a", "needs ground-truth labels", accent=P.neutral))
            else:
                d = (now[k] - base[k]) * 100
                cards.append(C.Kpi(label, f"{now[k]:.3f}", f"baseline {base[k]:.3f}",
                                   delta=f"{d:+.1f} pts" if abs(d) >= 0.05 else "no change",
                                   direction="up" if d > 0.05 else "down" if d < -0.05 else "flat",
                                   accent=P.series[2]))
        cards += [
            C.Kpi("Queue vs rules", f"{now['Queue reduction %']:.1f}", f"vs {now['Rule alerts']:,} rule alerts",
                  unit="%", accent=P.tiers["Low"]),
            C.Kpi("Analyst hours saved", f"{now['Hours saved']:.1f}", f"@ {mpc} min/case", unit="h",
                  delta=h_d, direction=h_dir, accent=P.tiers["High"]),
        ]
        st.markdown(C.kpi_bento(cards), unsafe_allow_html=True)
        for n in notes + res.notes:
            st.caption(f":material/info: {n}")

        with st.container(border=True):
            st.markdown(C.panel_title("Cut-off trade-off", "Precision, recall and workload for every possible "
                                      "High cut-off under the current levers (dotted line = selected)"),
                        unsafe_allow_html=True)
            st.plotly_chart(charts.threshold_tradeoff(S.threshold_curve(res.scored), P, float(high)),
                            config={"displaylogo": False})

        tiers_now = res.metrics["risk_tiers"]
        tiers_base = METRICS["risk_tiers"]
        mix = pd.DataFrame([{"Tier": f"{theme.TIER_GLYPHS[t]} {t}", "Baseline": tiers_base[t]["count"],
                             "Scenario": tiers_now[t]["count"],
                             "Change": tiers_now[t]["count"] - tiers_base[t]["count"],
                             "Anomaly rate": tiers_now[t]["anomaly_rate"]} for t in theme.TIER_ORDER])
        st.dataframe(mix, hide_index=True, column_config={
            "Baseline": st.column_config.NumberColumn(format="localized"),
            "Scenario": st.column_config.NumberColumn(format="localized"),
            "Change": st.column_config.NumberColumn(format="%+d"),
            "Anomaly rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})

    with st.container(border=True):
        st.markdown(C.panel_title("Scenario comparison", "Save lever settings to compare them side by side"),
                    unsafe_allow_html=True)
        all_saved = st.session_state.setdefault("scenarios", {})
        saved = all_saved.setdefault(key, [])
        n1, n2, n3 = st.columns([3, 1.2, 1], vertical_alignment="bottom")
        name = n1.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", key="w_name", max_chars=40)
        if n2.button("Save scenario", icon=":material/bookmark_add:", type="primary", width="stretch"):
            saved.append({**now, "Scenario": (name or f"Scenario {len(saved) + 1}").strip()})
            st.toast("Scenario saved.", icon=":material/check:")
        if n3.button("Clear", icon=":material/delete_sweep:", width="stretch", disabled=not saved):
            saved.clear()
        table = pd.DataFrame([base, *saved])
        if saved:
            st.plotly_chart(charts.scenario_comparison(table, P), config={"displaylogo": False})
        pct = st.column_config.NumberColumn(format="%.3f")
        st.dataframe(table, hide_index=True, column_config={
            "Triage precision": pct, "Triage recall": pct, "Triage F1": pct,
            "Contamination": st.column_config.NumberColumn(format="%.3f"),
            "Hours saved": st.column_config.NumberColumn(format="%.1f")})
        st.download_button("Download comparison (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="triage_scenarios.csv", mime="text/csv", icon=":material/download:",
                           disabled=not saved)


# --------------------------------------------------------------------------- #
# Score your own data
# --------------------------------------------------------------------------- #
NOT_PRESENT = "- not in file -"
MAP_FIELDS = [("account_id", "Account ID", True), ("timestamp", "Timestamp", True), ("amount", "Amount", True),
              ("txn_id", "Transaction ID", False), ("merchant_category", "Merchant category", False),
              ("country", "Country", False), ("channel", "Channel", False), ("is_foreign", "Is foreign (0/1)", False),
              ("ground_truth_anomaly", "Ground-truth label (0/1)", False), ("anomaly_type", "Anomaly type", False)]


@st.cache_data(show_spinner="Reading file...", max_entries=4)
def _read_upload(data: bytes, name: str) -> pd.DataFrame:
    return schema.read_table(data, name)


@st.cache_data(show_spinner=False)
def _sample_file(dataset_key: str, _df: pd.DataFrame) -> bytes:
    cols = [c for c in [*schema.CANONICAL_COLUMNS, *schema.LABEL_COLUMNS] if c in _df.columns]
    accounts = _df["account_id"].drop_duplicates().head(60)
    return _df.loc[_df["account_id"].isin(accounts), cols].to_csv(index=False).encode("utf-8")


def _discard_upload() -> None:
    st.session_state.pop("upload", None)
    st.session_state["use_upload"] = False


@guarded("Score Your Data")
def render_upload() -> None:
    st.markdown(C.panel_title("Score your own transactions",
                              "CSV, TSV or Parquet → schema validation → SQL controls → Isolation Forest → triage, "
                              "entirely in memory"), unsafe_allow_html=True)
    upload = st.session_state.get("upload")
    if upload:
        with st.container(border=True):
            ds = upload["metrics"]["dataset"]
            a, b, c = st.columns([3, 1.4, 1], vertical_alignment="center")
            a.markdown(f"**Active upload:** {upload['label']}  \n{ds['transactions']:,} transactions · "
                       f"{ds['accounts']:,} accounts · {ds['start']} → {ds['end']} · "
                       f"{'labelled' if upload['metrics'].get('has_labels') else 'unlabelled'}")
            b.toggle("Use across the console", key="use_upload")
            c.button("Discard", icon=":material/delete:", on_click=_discard_upload, width="stretch")
            for w in upload.get("warnings", []):
                st.caption(f":material/warning: {w}")

    left, right = st.columns([3, 2], gap="medium")
    with right, st.container(border=True):
        st.markdown("**File requirements**")
        st.markdown("- Required: an **account**, a **timestamp** and an **amount** column (any header names; "
                    "map them on the left).\n- Optional: transaction id, merchant category, country, channel, "
                    "foreign flag, and a 0/1 **ground-truth label** to unlock precision/recall.\n"
                    f"- Up to {schema.MAX_UPLOAD_ROWS:,} rows · invalid rows are dropped with a warning.")
        st.download_button("Download a sample file", _sample_file(_dataset_key(), DF) if DATA["source"] == "demo"
                           else b"", file_name="sample_transactions.csv", mime="text/csv",
                           icon=":material/download:", disabled=DATA["source"] != "demo", width="stretch")
    with left:
        file = st.file_uploader("Transaction file", type=["csv", "txt", "tsv", "parquet", "pq"], key="up_file")
    if file is None:
        return
    try:
        raw = _read_upload(file.getvalue(), file.name)
    except schema.SchemaError as exc:
        st.error(f"Could not read **{file.name}**: {exc}", icon=":material/error:")
        return

    with st.container(border=True):
        st.markdown(C.panel_title("Column mapping", f"{len(raw):,} rows × {raw.shape[1]} columns detected · "
                                  "auto-mapped from header names, override any field"), unsafe_allow_html=True)
        st.dataframe(raw.head(6), hide_index=True)
        suggested = schema.suggest_column_mapping(list(raw.columns))
        options = [NOT_PRESENT, *map(str, raw.columns)]
        grid = st.columns(5)
        mapping: dict[str, str | None] = {}
        for i, (fld, label, required) in enumerate(MAP_FIELDS):
            default = suggested.get(fld)
            choice = grid[i % 5].selectbox(label + (" *" if required else ""), options,
                                           index=options.index(default) if default in options else 0,
                                           key=f"map_{fld}_{file.name}")
            mapping[fld] = None if choice == NOT_PRESENT else choice
        missing = [label for fld, label, req in MAP_FIELDS if req and not mapping[fld]]
        chosen = [v for v in mapping.values() if v]
        dupes = sorted({v for v in chosen if chosen.count(v) > 1})
        if missing:
            st.warning(f"Map the required field(s): {', '.join(missing)}.", icon=":material/warning:")
        if dupes:
            st.warning(f"Each source column can map to one field only: {', '.join(dupes)}.", icon=":material/warning:")
        if st.button("Score dataset", icon=":material/bolt:", type="primary", disabled=bool(missing or dupes)):
            with st.spinner("Validating, running SQL controls and the Isolation Forest..."):
                try:
                    ds = score_dataframe(raw, mapping=mapping, auto_map=False)
                except (schema.SchemaError, ValueError) as exc:
                    st.error(f"Could not score this file: {exc}", icon=":material/error:")
                    return
            scored = ds.scored
            scored["risk_tier"] = scored["risk_tier"].astype(str)
            st.session_state["upload"] = {"df": scored, "metrics": ds.metrics, "label": file.name,
                                          "source": "upload", "warnings": ds.warnings}
            st.session_state["use_upload"] = True
            st.session_state.pop("selected_txns", None)
            st.rerun()


with tab_overview:
    render_overview()
with tab_investigate:
    render_investigate()
with tab_queue:
    render_queue()
with tab_deep:
    render_deep_dive()
with tab_whatif:
    render_whatif()
with tab_upload:
    render_upload()

state.persist_session(PERSIST_KEYS)
