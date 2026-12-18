"""Overview: headline numbers, key findings, risk map, rule charts, activity over time and comparison."""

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
    tri, rules = comp.get("Combined score", {}), comp.get("Fixed rules", {})
    mobile = ctx.pack.key == "mobile_money"
    scope = " · unseen test days" if mobile else ""
    tiers = ctx.metrics.get("risk_tiers", {})
    priority_all = sum(tiers.get(t, {}).get("count", 0) for t in ("Critical", "High"))
    entities = (f"{d.get('accounts', 0):,} senders · {d.get('counterparties', 0):,} receivers" if mobile
                else f"{d.get('accounts', 0):,} accounts")
    cards = [C.Kpi("Payments checked", f"{d.get('transactions', 0):,}", entities, accent=P.accent)]
    if mobile and q.get("fraud_value_intercepted") is not None:
        cards.append(C.Kpi("Fraud money stopped", _money(q["fraud_value_intercepted"]),
                           f"in the high-risk list{scope}", accent=P.tiers["Critical"],
                           delta=f"{(tri.get('value_recall') or 0):.1%} of all fraud money", direction="up"))
    else:
        cards.append(C.Kpi("Flagged payments shown", f"{len(ctx.view):,}",
                           f"{len(ctx.view) / max(len(ctx.frame), 1):.1%} of all payments · after filters",
                           accent=P.tiers["Medium"]))
    cards.append(C.Kpi("High-risk cases", f"{priority_all:,}", "Critical + High, all payments" if mobile
                       else "Critical + High",
                       delta=f"{q['static_rules_queue'] - q['triage_priority_queue']:,} fewer than rules alone{scope}",
                       direction="up" if q.get("queue_reduction_pct", 0) > 0 else "down", accent=P.tiers["High"]))
    if ctx.has_labels and tri.get("precision") is not None:
        dp = (tri["precision"] - rules.get("precision", 0)) * 100
        cards.append(C.Kpi("Real fraud · Fraud caught", f"{tri['precision']:.0%} · {tri['recall']:.1%}",
                           f"share of alerts that were fraud · share of fraud found{scope}",
                           delta=f"{dp:+.1f} points more accurate than rules",
                           direction="up" if dp >= 0 else "down", accent=P.series[2]))
    else:
        cards.append(C.Kpi("Real fraud · Fraud caught", "n/a", "this data has no known fraud marked",
                           accent=P.neutral))
    cards += [
        C.Kpi("Fewer cases to review", f"{q.get('queue_reduction_pct', 0):.1f}", f"compared with rules alone{scope}",
              unit="%",
              delta=f"{q['static_rules_queue']:,} → {q['triage_priority_queue']:,}",
              direction="up" if q.get("queue_reduction_pct", 0) > 0 else "down", accent=P.tiers["Low"]),
        C.Kpi("Staff hours saved", f"{q.get('analyst_hours_saved_annualized', 0):,.0f}", "per year (estimated)",
              unit="h", delta=f"{q.get('analyst_hours_saved', 0):,.0f} h in {q.get('cycle_days', 30):g} days",
              direction="up" if q.get("analyst_hours_saved", 0) > 0 else "down", accent=P.tiers["Medium"]),
    ]
    return cards


def insights(ctx: Ctx) -> list[str]:
    comp, q = ctx.comp, ctx.queue
    tri, rules = comp.get("Combined score", {}), comp.get("Fixed rules", {})
    out = []
    if ctx.has_labels and tri.get("recall") is not None:
        out.append(C.insight(
            "Far fewer cases, same protection",
            f"The combined score sends {q['triage_priority_queue']:,} cases for review instead of the "
            f"{q['static_rules_queue']:,} the rules raise on their own ({q['queue_reduction_pct']:.1f}% fewer), and "
            f"still finds {tri['recall']:.1%} of the fraud (rules alone: {rules.get('recall', 0):.1%}).", "good"))
    ab = ctx.metrics.get("evaluation", {}).get("ablation")
    if ab:
        beh = comp.get("AI model (no balance data)", {})
        out.append(C.insight(
            "A word of caution",
            "These results look almost perfect because PaySim is simulated data: its account balances nearly give "
            "away which payments are fraud. Without balance information the AI still flags fraud correctly "
            f"{beh.get('precision', 0):.0%} of the time and finds {beh.get('recall', 0):.0%} of it - a fairer "
            "guide to how it would do on real bank data.", "warn"))
    controls = ctx.metrics.get("controls")
    if controls and ctx.has_labels:
        best = max(controls, key=lambda c: (c.get("precision") or 0) * (c.get("recall") or 0))
        noisy = max(controls, key=lambda c: c["flagged"])
        out.append(C.insight(
            "Which rules work",
            f'"{best["label"]}" is the most reliable rule: {best["precision"]:.0%} of its alerts are real fraud and it '
            f'finds {best["recall"]:.0%} of all fraud. "{noisy["label"]}" raises the most alerts '
            f'({noisy["flagged"]:,}) but only {noisy["precision"]:.1%} are real - worth adjusting on the Try Changes '
            "page.", "accent"))
    elif ctx.has_labels:
        ml_only = (ctx.frame["rule_flag"] == 0) & (ctx.frame["ml_flag"] == 1)
        caught = int((ml_only & (ctx.frame["ground_truth_anomaly"] == 1)).sum())
        out.append(C.insight(
            "What the rules miss",
            f"The AI spotted {int(ml_only.sum()):,} suspicious payments that broke no rule; {caught:,} of them really "
            "were fraud - cases the rules alone would have missed.", "accent"))
    fp = q.get("false_positive_reduction_pct")
    if fp is not None and len(out) < 3:
        out.append(C.insight("Fewer false alarms", f"{fp:.1f}% fewer false alarms than the rules alone.", "good"))
    return out[:3]


def _selection_panel(ctx: Ctx) -> None:
    sel = selected_ids()
    st.markdown(C.panel_title("Your selection", "Also used by the Review List and Account Lookup"),
                unsafe_allow_html=True)
    if not sel:
        counts = ctx.view["risk_tier"].value_counts().reindex(theme.TIER_ORDER, fill_value=0)
        st.markdown(C.tier_counts(counts.to_dict()), unsafe_allow_html=True)
        st.caption("Click or drag around dots on the chart to look at those payments here.")
        return
    s = ctx.view[ctx.view["txn_id"].isin(sel)]
    ent = ctx.pack.entity_column
    rows = [("Selected", f"{len(s):,}"), ("Money involved", f"${s['amount'].sum():,.0f}"),
            (f"{ctx.pack.entity_label}s", f"{s[ent].nunique():,}"),
            ("Average risk score", f"{s['triage_score'].mean():.0f}"),
            ("High risk", f"{int(s['risk_tier'].isin(['Critical', 'High']).sum()):,}")]
    if ctx.has_labels:
        rows.append(("Known fraud", f"{int(s['ground_truth_anomaly'].sum()):,}"))
    st.markdown(C.stat_rows(rows), unsafe_allow_html=True)
    top = s.nlargest(6, "triage_score")[["txn_id", ent, "triage_score"]]
    st.dataframe(top, hide_index=True, height=230, column_config={
        "txn_id": "Payment", ent: ctx.pack.entity_label,
        "triage_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.0f")})
    if st.button("Clear selection", icon=":material/deselect:", width="stretch"):
        st.session_state["selected_txns"] = []
        st.rerun()


def benchmark(ctx: Ctx) -> None:
    with st.container(border=True):
        unseen = ctx.metrics.get("evaluation", {}).get("scope")
        st.markdown(C.panel_title("Which approach works best?",
                                  "Each approach checked against the payments we know were fraud"
                                  + (" · on days the AI never saw" if unseen else "")), unsafe_allow_html=True)
        st.plotly_chart(charts.benchmark_chart(ctx.metrics, ctx.P), config=PLOT)
        comp = pd.DataFrame(ctx.metrics["comparison"])
        keep = [c for c in ("approach", "precision", "recall", "f1", "value_recall", "flagged", "true_positives",
                            "false_positives") if c in comp]
        a, b = st.columns([3, 2], gap="medium")
        with a:
            st.dataframe(comp[keep], hide_index=True, column_config={
                "approach": "Approach",
                "precision": st.column_config.NumberColumn("Alerts that were fraud", format="percent"),
                "recall": st.column_config.NumberColumn("Fraud caught", format="percent"),
                "f1": st.column_config.NumberColumn("Overall score", format="%.2f",
                                                    help="Balances the two columns before it (1.00 is perfect)."),
                "value_recall": st.column_config.ProgressColumn("Fraud money caught", format="percent",
                                                                min_value=0, max_value=1),
                "flagged": st.column_config.NumberColumn("Alerts", format="localized"),
                "true_positives": st.column_config.NumberColumn("Real fraud", format="localized"),
                "false_positives": st.column_config.NumberColumn("False alarms", format="localized")})
        with b:
            by_type = ctx.metrics.get("recall_by_anomaly_type") or {}
            if by_type:
                t = pd.DataFrame(by_type).T.reset_index().rename(columns={"index": "Kind of fraud", "count": "Cases"})
                t["Kind of fraud"] = t["Kind of fraud"].str.replace("_", " ").str.capitalize()
                st.caption("Share of each kind of fraud that each approach caught")
                st.dataframe(t, hide_index=True, column_config={
                    "Cases": st.column_config.NumberColumn(format="%d"),
                    **{c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
                       for c in t.columns if c not in ("Kind of fraud", "Cases")}})
            else:
                st.caption("A breakdown by kind of fraud needs data where fraud is marked.")
        with st.expander("How the risk score works", icon=":material/help:"):
            cfg = ctx.metrics.get("config", {})
            ctl = "\n".join(f"  - **{c.label}:** {c.description}" for c in ctx.pack.controls)
            st.markdown(
                f"- **Simple rules** look for known warning signs:\n{ctl}\n"
                "- **Rule strength (0-100):** the worse a rule is broken, the higher this goes.\n"
                f"- **AI score (0-100):** the {ctx.pack.score_label.lower()}, learned from past payments.\n"
                f"- **Risk score:** if a rule was broken, it is {cfg.get('rule_weight', 0):.0%} rule strength + "
                f"{1 - cfg.get('rule_weight', 0):.0%} AI score; otherwise it is "
                f"{cfg.get('ml_only_weight', 0):.0%} of the AI score.\n"
                f"- **Risk levels:** Critical from {cfg.get('critical_threshold', 85):.0f} · "
                f"High from {cfg.get('high_threshold', 65):.0f}"
                f" · Medium from {cfg.get('medium_threshold', 40):.0f} · Low below that.")


@guarded("Overview")
def render(ctx: Ctx) -> None:
    P = ctx.P
    st.markdown(C.page_hero("Overview",
                            "How many risky payments were found, how accurate the checks are, and how much "
                            "review time they save.", kicker=ctx.pack.name), unsafe_allow_html=True)
    st.markdown(C.kpi_bento(kpis(ctx)), unsafe_allow_html=True)
    found = insights(ctx)
    if found:
        st.markdown('<div class="insights">' + "".join(found) + "</div>", unsafe_allow_html=True)
    if ctx.filters.active_labels():
        st.markdown(C.chips(ctx.filters.active_labels(), cls=""), unsafe_allow_html=True)

    view = ctx.view
    rule_labels = ctx.pack.rule_labels
    if view.empty:
        st.markdown(C.empty_state("Nothing matches these filters. Loosen one or press Clear all."),
                    unsafe_allow_html=True)
    else:
        left, right = st.columns([7, 3], gap="medium")
        y_col, y_label = ctx.scatter_y
        with left, st.container(border=True):
            st.markdown(C.panel_title("Risk map: payment size vs AI score",
                                      "Each dot is a flagged payment · hover for details · click or drag to select"),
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
            st.markdown(C.panel_title("Alerts by rule", "How many payments each rule flagged · real fraud vs false "
                                      "alarm" if ctx.has_labels else "How many payments each rule flagged"),
                        unsafe_allow_html=True)
            st.plotly_chart(charts.rule_breakdown(view, P, rule_labels), config=PLOT)
        with c2, st.container(border=True):
            st.markdown(C.panel_title("Which alerts happen together", "How often two rules, the AI or known fraud "
                                      "flag the same payment"),
                        unsafe_allow_html=True)
            st.plotly_chart(charts.rule_overlap_heatmap(view, P, rule_labels), config=PLOT)

    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        headline = ctx.pack.headline
        scope = " · all payments" if ctx.hourly is not None else ""
        top_l.markdown(C.panel_title("Flagged payments over time", f"How many payments were flagged each day, with "
                                     f'"{headline.label.lower()}" alerts underneath{scope}'),
                       unsafe_allow_html=True)
        freq = top_r.segmented_control("Granularity", ["Daily", "Hourly"], key="pulse_freq", default="Daily",
                                       label_visibility="collapsed")
        f = "h" if freq == "Hourly" else "D"
        if ctx.hourly is not None:
            st.plotly_chart(charts.pulse_from_hourly(ctx.hourly, P, f, headline.label), config=PLOT)
        elif view.empty:
            st.markdown(C.empty_state("No flagged payments to show."), unsafe_allow_html=True)
        else:
            st.plotly_chart(charts.anomaly_pulse(view, P, f, headline.column, headline.label), config=PLOT)

    benchmark(ctx)
