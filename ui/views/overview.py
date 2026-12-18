"""Overview: KPIs, auto-generated findings, risk map, control analytics, pulse and benchmark."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts, theme
from ui import components as C
from ui.context import Ctx, guarded, selected_ids

PLOT = {"displaylogo": False}


def _money(v: float) -> str:
    v = float(v or 0)
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"${v / div:,.2f}{unit}"
    return f"${v:,.0f}"


def kpis(ctx: Ctx) -> list[C.Kpi]:
    P, d, q, comp = ctx.P, ctx.metrics.get("dataset", {}), ctx.queue, ctx.comp
    tri, rules = comp.get("Combined Triage", {}), comp.get("Static SQL Rules", {})
    mobile = ctx.pack.key == "mobile_money"
    scope = " · test window" if mobile else ""
    tiers = ctx.metrics.get("risk_tiers", {})
    priority_all = sum(tiers.get(t, {}).get("count", 0) for t in ("Critical", "High"))
    entities = (f"{d.get('accounts', 0):,} payers · {d.get('counterparties', 0):,} recipients" if mobile
                else f"{d.get('accounts', 0):,} accounts tested")
    cards = [C.Kpi("Transactions tested", f"{d.get('transactions', 0):,}", entities, accent=P.accent)]
    if mobile and q.get("fraud_value_intercepted") is not None:
        cards.append(C.Kpi("Fraud $ intercepted", _money(q["fraud_value_intercepted"]),
                           f"priority queue{scope}", accent=P.tiers["Critical"],
                           delta=f"{(tri.get('value_recall') or 0):.1%} of fraud value", direction="up"))
    else:
        cards.append(C.Kpi("Exceptions in view", f"{len(ctx.view):,}",
                           f"{len(ctx.view) / max(len(ctx.frame), 1):.1%} of population · filtered",
                           accent=P.tiers["Medium"]))
    cards.append(C.Kpi("Critical / High cases", f"{priority_all:,}", "full ledger" if mobile else "priority queue",
                       delta=f"{q['static_rules_queue'] - q['triage_priority_queue']:,} fewer than rules{scope}",
                       direction="up" if q.get("queue_reduction_pct", 0) > 0 else "down", accent=P.tiers["High"]))
    if ctx.has_labels and tri.get("precision") is not None:
        dp = (tri["precision"] - rules.get("precision", 0)) * 100
        cards.append(C.Kpi("Precision · Recall · F1", f"{tri['precision']:.2f} · {tri['recall']:.2f} · {tri['f1']:.2f}",
                           f"combined triage{scope}", delta=f"{dp:+.1f} pts precision vs rules",
                           direction="up" if dp >= 0 else "down", accent=P.series[2]))
    else:
        cards.append(C.Kpi("Precision · Recall · F1", "n/a", "no ground-truth labels", accent=P.neutral))
    cards += [
        C.Kpi("Queue reduction", f"{q.get('queue_reduction_pct', 0):.1f}", f"vs static rule alerts{scope}", unit="%",
              delta=f"{q['static_rules_queue']:,} → {q['triage_priority_queue']:,}",
              direction="up" if q.get("queue_reduction_pct", 0) > 0 else "down", accent=P.tiers["Low"]),
        C.Kpi("Analyst hours saved", f"{q.get('analyst_hours_saved_annualized', 0):,.0f}", "per year (annualised)",
              unit="h", delta=f"{q.get('analyst_hours_saved', 0):,.0f} h in {q.get('cycle_days', 30):g} days",
              direction="up" if q.get("analyst_hours_saved", 0) > 0 else "down", accent=P.tiers["Medium"]),
    ]
    return cards


def insights(ctx: Ctx) -> list[str]:
    comp, q = ctx.comp, ctx.queue
    tri, rules = comp.get("Combined Triage", {}), comp.get("Static SQL Rules", {})
    out = []
    if ctx.has_labels and tri.get("recall") is not None:
        out.append(C.insight(
            "Smaller queue, same coverage",
            f"Combined triage reviews {q['triage_priority_queue']:,} cases instead of {q['static_rules_queue']:,} rule "
            f"alerts ({q['queue_reduction_pct']:.1f}% fewer) while recall moves from {rules.get('recall', 0):.1%} "
            f"to {tri['recall']:.1%}.", "good"))
    ab = ctx.metrics.get("evaluation", {}).get("ablation")
    if ab:
        beh = comp.get("Behaviour-only Model", {})
        out.append(C.insight(
            "Leakage audit",
            f"With balance fields the model reaches PR-AUC {ab['full_model']['average_precision']:.4f}; without them "
            f"{ab['behaviour_only']['average_precision']:.4f}. PaySim balances nearly encode the label, so the "
            f"behaviour-only model (precision {beh.get('precision', 0):.2f}, recall {beh.get('recall', 0):.2f}) is the "
            "honest estimate for a real ledger.", "warn"))
    controls = ctx.metrics.get("controls")
    if controls and ctx.has_labels:
        best = max(controls, key=lambda c: (c.get("precision") or 0) * (c.get("recall") or 0))
        noisy = max(controls, key=lambda c: c["flagged"])
        out.append(C.insight(
            "Control effectiveness",
            f"{best['label']} is the sharpest control "
            f"(precision {best['precision']:.0%}, recall {best['recall']:.0%}); "
            f"{noisy['label']} generates the most alerts ({noisy['flagged']:,}) at {noisy['precision']:.1%} precision "
            "- a tuning candidate in the What-If lab.", "accent"))
    elif ctx.has_labels:
        ml_only = (ctx.frame["rule_flag"] == 0) & (ctx.frame["ml_flag"] == 1)
        caught = int((ml_only & (ctx.frame["ground_truth_anomaly"] == 1)).sum())
        out.append(C.insight(
            "What the rules miss",
            f"The Isolation Forest escalates {int(ml_only.sum()):,} transactions no control fired on; {caught:,} are "
            "confirmed anomalies - coverage static SQL alone would not have.", "accent"))
    fp = q.get("false_positive_reduction_pct")
    if fp is not None and len(out) < 3:
        out.append(C.insight("False positives", f"{fp:.1f}% fewer false-positive reviews than static rules.", "good"))
    return out[:3]


def _selection_panel(ctx: Ctx) -> None:
    sel = selected_ids()
    st.markdown(C.panel_title("Selection", "Synced with the queue and Entity 360"), unsafe_allow_html=True)
    if not sel:
        counts = ctx.view["risk_tier"].value_counts().reindex(theme.TIER_ORDER, fill_value=0)
        st.markdown(C.tier_counts(counts.to_dict()), unsafe_allow_html=True)
        st.caption("Lasso or click points to inspect them here, filter the case queue and open Entity 360.")
        return
    s = ctx.view[ctx.view["txn_id"].isin(sel)]
    ent = ctx.pack.entity_column
    rows = [("Selected", f"{len(s):,}"), ("Exposure", f"${s['amount'].sum():,.0f}"),
            (f"{ctx.pack.entity_label}s", f"{s[ent].nunique():,}"), ("Mean triage", f"{s['triage_score'].mean():.0f}"),
            ("Priority", f"{int(s['risk_tier'].isin(['Critical', 'High']).sum()):,}")]
    if ctx.has_labels:
        rows.append(("Confirmed anomalies", f"{int(s['ground_truth_anomaly'].sum()):,}"))
    st.markdown(C.stat_rows(rows), unsafe_allow_html=True)
    top = s.nlargest(6, "triage_score")[["txn_id", ent, "triage_score"]]
    st.dataframe(top, hide_index=True, height=230, column_config={
        "txn_id": "Txn", ent: ctx.pack.entity_label,
        "triage_score": st.column_config.ProgressColumn("Triage", min_value=0, max_value=100, format="%.0f")})
    if st.button("Clear selection", icon=":material/deselect:", width="stretch"):
        st.session_state["selected_txns"] = []
        st.rerun()


def benchmark(ctx: Ctx) -> None:
    with st.container(border=True):
        scope = ctx.metrics.get("evaluation", {}).get("scope") or "full population"
        st.markdown(C.panel_title("Approach benchmark", f"Every approach scored against ground truth · {scope}"),
                    unsafe_allow_html=True)
        st.plotly_chart(charts.benchmark_chart(ctx.metrics, ctx.P), config=PLOT)
        comp = pd.DataFrame(ctx.metrics["comparison"])
        keep = [c for c in ("approach", "precision", "recall", "f1", "value_recall", "flagged", "true_positives",
                            "false_positives") if c in comp]
        a, b = st.columns([3, 2], gap="medium")
        with a:
            st.dataframe(comp[keep], hide_index=True, column_config={
                "approach": "Approach", **{c: st.column_config.NumberColumn(c.title(), format="%.3f")
                                           for c in ("precision", "recall", "f1")},
                "value_recall": st.column_config.ProgressColumn("Value recall", format="percent", min_value=0,
                                                                max_value=1),
                **{c: st.column_config.NumberColumn(c.replace("_", " ").capitalize(), format="localized")
                   for c in ("flagged", "true_positives", "false_positives")}})
        with b:
            by_type = ctx.metrics.get("recall_by_anomaly_type") or {}
            if by_type:
                t = pd.DataFrame(by_type).T.reset_index().rename(columns={"index": "Anomaly type", "count": "n"})
                t["Anomaly type"] = t["Anomaly type"].str.replace("_", " ").str.title()
                pct = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
                st.dataframe(t, hide_index=True, column_config={
                    "n": st.column_config.NumberColumn(format="%d"),
                    **{c: pct for c in t.columns if c not in ("Anomaly type", "n")}})
            else:
                st.caption("Recall by anomaly type requires ground-truth labels.")
        with st.expander("How the triage score works", icon=":material/help:"):
            cfg = ctx.metrics.get("config", {})
            ctl = "\n".join(f"  - **{c.label}:** {c.description}" for c in ctx.pack.controls)
            st.markdown(
                f"- **SQL controls (DuckDB window functions):**\n{ctl}\n"
                "- **Rule severity (0-100)** scales with how badly a control is breached.\n"
                f"- **Model score:** {ctx.pack.score_label} (0-100).\n"
                f"- **Triage:** a control fired → `{cfg.get('rule_weight', 0):.0%} × severity + "
                f"{1 - cfg.get('rule_weight', 0):.0%} × model`; "
                f"otherwise `{cfg.get('ml_only_weight', 0):.0%} × model`.\n"
                f"- **Tiers:** Critical ≥ {cfg.get('critical_threshold', 85):.0f} · "
                f"High ≥ {cfg.get('high_threshold', 65):.0f}"
                f" · Medium ≥ {cfg.get('medium_threshold', 40):.0f} · Low otherwise.")


@guarded("Overview")
def render(ctx: Ctx) -> None:
    P = ctx.P
    st.markdown(C.page_hero("Executive overview",
                            "How the controls and models performed, where the risk concentrates, and how much "
                            "analyst time the triage saves.", kicker=ctx.pack.name), unsafe_allow_html=True)
    st.markdown(C.kpi_bento(kpis(ctx)), unsafe_allow_html=True)
    found = insights(ctx)
    if found:
        st.markdown('<div class="insights">' + "".join(found) + "</div>", unsafe_allow_html=True)
    if ctx.filters.active_labels():
        st.markdown(C.chips(ctx.filters.active_labels(), cls=""), unsafe_allow_html=True)

    view = ctx.view
    rule_labels = ctx.pack.rule_labels
    if view.empty:
        st.markdown(C.empty_state("No exceptions match the current filters. Relax a filter or press Reset filters."),
                    unsafe_allow_html=True)
    else:
        left, right = st.columns([7, 3], gap="medium")
        y_col, y_label = ctx.scatter_y
        with left, st.container(border=True):
            st.markdown(C.panel_title(f"Risk map · amount vs {y_label.split(' (')[0].lower()}",
                                      "Lasso, box or click points to select · hover for the audit card"),
                        unsafe_allow_html=True)
            fig = charts.scatter_amount_vs_ml(view, P, highlight=selected_ids() or None, y_col=y_col, y_label=y_label)
            event = st.plotly_chart(fig, key="scatter", on_select="rerun", selection_mode=("points", "box", "lasso"),
                                    config=PLOT)
            picked = [pt["customdata"][0] for pt in (event.selection.points if event else []) if pt.get("customdata")]
            if picked != st.session_state.get("_last_pick"):
                st.session_state["_last_pick"] = picked
                st.session_state["selected_txns"] = picked
                if picked:
                    first = view[view["txn_id"] == picked[0]]
                    if not first.empty:
                        st.session_state["deep_entity"] = first.iloc[0][ctx.pack.entity_column]
                        st.session_state["deep_txn"] = picked[0]
        with right, st.container(border=True):
            _selection_panel(ctx)

        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(border=True):
            st.markdown(C.panel_title("Control breakdown", "Exceptions per control · confirmed vs false positive"
                                      if ctx.has_labels else "Exceptions per control"), unsafe_allow_html=True)
            st.plotly_chart(charts.rule_breakdown(view, P, rule_labels), config=PLOT)
        with c2, st.container(border=True):
            st.markdown(C.panel_title("Control overlap matrix", "How often controls, models and ground truth co-fire"),
                        unsafe_allow_html=True)
            st.plotly_chart(charts.rule_overlap_heatmap(view, P, rule_labels), config=PLOT)

    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        headline = ctx.pack.headline
        scope = " · full ledger" if ctx.hourly is not None else ""
        top_l.markdown(C.panel_title("Anomaly pulse", f"Exception volume over time with rolling "
                                     f"{headline.label.lower()} alerts{scope}"),
                       unsafe_allow_html=True)
        freq = top_r.segmented_control("Granularity", ["Daily", "Hourly"], key="pulse_freq", default="Daily",
                                       label_visibility="collapsed")
        f = "h" if freq == "Hourly" else "D"
        if ctx.hourly is not None:
            st.plotly_chart(charts.pulse_from_hourly(ctx.hourly, P, f, headline.label), config=PLOT)
        elif view.empty:
            st.markdown(C.empty_state("No exceptions in the current view."), unsafe_allow_html=True)
        else:
            st.plotly_chart(charts.anomaly_pulse(view, P, f, headline.column, headline.label), config=PLOT)

    benchmark(ctx)
