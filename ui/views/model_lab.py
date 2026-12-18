"""How Accurate?: test design, likely ranges, ranking curves, capacity, calibration, importance, model card."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import evaluation as E
from src.paysim.transform import BASE_TIMESTAMP
from ui import components as C
from ui import lab_charts as L
from ui.context import Ctx, guarded

PLOT = {"displaylogo": False}


@st.cache_data(show_spinner="Working out the accuracy charts...", max_entries=6)
def _computed_eval(key: str, _frame: pd.DataFrame, score_col: str, rule_labels: dict) -> dict:
    """Evaluation for datasets scored without the offline pipeline (retail demo, uploads)."""
    f = _frame
    y, amt = f["ground_truth_anomaly"].to_numpy(int), f["amount"].to_numpy(float)
    scores = {"Combined score": f["triage_score"], "Unusual-activity detector": f[score_col]}
    comparison = []
    for name, col in (("Fixed rules", "rule_flag"), ("Unusual-activity detector", "ml_flag"),
                      ("Combined score", "priority_flag")):
        r = E.prf_with_ci(y, f[col].to_numpy(int))
        comparison.append({"approach": name, **r, "flagged": int(f[col].sum()),
                           "value_recall": E.amount_recall(y, f[col].to_numpy(int), amt)})
    controls = []
    for col, label in rule_labels.items():
        c = E.confusion(y, f[col].to_numpy(int))
        controls.append({"label": label, "flagged": int(f[col].sum()),
                         "precision": round(c["tp"] / max(c["tp"] + c["fp"], 1), 4),
                         "recall": round(c["tp"] / max(c["tp"] + c["fn"], 1), 4),
                         "value_recall": E.amount_recall(y, f[col].to_numpy(int), amt)})
    return {"comparison": comparison, "controls": controls,
            "curves": {k: E.pr_curve(y, v) for k, v in scores.items()},
            "roc": {k: E.roc_points(y, v) for k, v in scores.items()},
            "capacity": {k: E.capacity_curve(y, v, amt) for k, v in scores.items()}}


def _ci_table(comparison: list[dict]) -> pd.DataFrame:
    rows = []
    for r in comparison:
        if r.get("precision") is None:
            continue
        row = {"Approach": r["approach"], "Alerts": r.get("flagged")}
        for m, name in (("precision", "Alerts that were fraud"), ("recall", "Fraud caught"), ("f1", "Overall score")):
            ci = r.get(f"{m}_ci")
            row[name] = r[m]
            row[f"{name}: likely range"] = f"{ci[0]:.1%} to {ci[1]:.1%}" if ci and m != "f1" else (
                f"{ci[0]:.2f} to {ci[1]:.2f}" if ci else "-")
        row["Fraud money caught"] = r.get("value_recall")
        rows.append(row)
    return pd.DataFrame(rows)


@guarded("How Accurate?")
def render(ctx: Ctx) -> None:
    P = ctx.P
    ev = ctx.metrics.get("evaluation") or {}
    st.markdown(C.page_hero("How accurate is it?",
                            "How well each approach really works, tested fairly: how many alerts were real fraud, how "
                            "much fraud was found, how sure we can be, and what the AI pays attention to.",
                            kicker="Accuracy"), unsafe_allow_html=True)
    if not ctx.has_labels:
        st.markdown(C.empty_state("This data doesn't say which payments were really fraud, so accuracy can't be "
                                  "measured. Pick data with known fraud on the left."), unsafe_allow_html=True)
        return

    if ev.get("curves"):
        comparison, curves, roc, capacity = ctx.metrics["comparison"], ev["curves"], ev.get("roc", {}), ev["capacity"]
        controls = ctx.metrics.get("controls", [])
    else:
        computed = _computed_eval(ctx.key, ctx.frame, "ml_anomaly_score", ctx.pack.rule_labels)
        comparison, curves, roc, capacity = (computed["comparison"], computed["curves"], computed["roc"],
                                             computed["capacity"])
        controls = computed["controls"]
        st.caption(":material/info: Measured on all payments in this data. The PaySim data goes further and tests "
                   "on later days the AI never saw.")

    # ---- findings -------------------------------------------------------------
    cards = []
    ab = ev.get("ablation")
    if ab:
        cards.append(C.insight("Why the scores look so good",
                               "In this simulated data, account balances almost give the answer away. The AI scores "
                               f"{ab['full_model']['average_precision']:.4f} out of 1 with balances but "
                               f"{ab['behaviour_only']['average_precision']:.2f} without them. The \"account emptied\" "
                               f"rule alone is right {ab['drain_rule_alone']['precision']:.0%} of the time - a quirk "
                               "of the simulation, not real skill.", "warn"))
    if ev.get("prior_shift"):
        sp = ev["split"]
        cards.append(C.insight("A fair test",
                               f"The AI learned from days {sp['train']['days'][0]:g}-{sp['train']['days'][1]:g}, was "
                               f"tuned on days {sp['valid']['days'][0]:g}-{sp['valid']['days'][1]:g}, "
                               "and was tested on "
                               f"days {sp['test']['days'][0]:g}-{sp['test']['days'][1]:g}, which it never saw. Fraud "
                               f"was {ev['prior_shift']:.1f}x more common in those test days.", "accent"))
    cal = ev.get("calibration", {}).get("test")
    if cal:
        cards.append(C.insight("Scores you can read as chances",
                               "An AI score of 30 means roughly a 30% chance of fraud. On the test days the average "
                               f"error was tiny ({cal['brier']:.5f}).", "good"))
    best = max((c for c in curves.values() if c.get("average_precision") is not None),
               key=lambda c: c["average_precision"], default=None)
    if best and len(cards) < 3:
        name = next(k for k, v in curves.items() if v is best)
        cards.append(C.insight("Best at putting fraud first", f"{name} ranks fraud highest: it scores "
                               f"{best['average_precision']:.2f} out of 1 on this.", "good"))
    if cards:
        st.markdown('<div class="insights">' + "".join(cards[:3]) + "</div>", unsafe_allow_html=True)

    # ---- evaluation design ----------------------------------------------------
    if ev.get("split") and ctx.hourly is not None:
        with st.container(border=True):
            st.markdown(C.panel_title("How it was tested", "The AI learned from earlier days and was tested on "
                                      "later days it had never seen - like a real exam"), unsafe_allow_html=True)
            a, b = st.columns([3, 1.3], gap="medium")
            a.plotly_chart(L.split_timeline(ctx.hourly, ev["split"], P, pd.Timestamp(BASE_TIMESTAMP)), config=PLOT)
            cfg = ctx.metrics.get("config", {})
            names = {"train": "Learning days", "valid": "Tuning days", "test": "Test days"}
            rows = [(names.get(k, k.title()), f"{v['rows']:,} payments · {v['frauds']:,} fraud")
                    for k, v in sorted(ev["split"].items(), key=lambda kv: kv[1]["steps"][0])]
            rows += [("Normal payments used to learn", f"{cfg.get('negative_sample_rate', 0):.0%} sample (all fraud)"),
                     ("AI alert level", f"score {cfg.get('gb_threshold', 0):.0f}+ (set on tuning days)"),
                     ("AI without balances alert level", f"score {cfg.get('behaviour_threshold', 0):.0f}+"),
                     ("Likely ranges", "re-checked 2,000 times on reshuffled data")]
            b.markdown(C.stat_rows(rows), unsafe_allow_html=True)

    # ---- intervals ---------------------------------------------------------------
    with st.container(border=True):
        st.markdown(C.panel_title("Accuracy of each approach, with likely ranges",
                                  "Left: how many alerts were real fraud · right: how much fraud was found · a wider "
                                  "bar means we are less sure"), unsafe_allow_html=True)
        st.plotly_chart(L.ci_forest(comparison, P), config=PLOT)
        st.dataframe(_ci_table(comparison), hide_index=True, column_config={
            **{c: st.column_config.NumberColumn(format="percent") for c in ("Alerts that were fraud", "Fraud caught")},
            "Overall score": st.column_config.NumberColumn(format="%.2f"),
            "Alerts": st.column_config.NumberColumn(format="localized"),
            "Fraud money caught": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})

    # ---- curves -----------------------------------------------------------------------
    a, b = st.columns(2, gap="medium")
    with a, st.container(border=True):
        st.markdown(C.panel_title("Finding more fraud vs raising false alarms",
                                  "Higher and further right is better"),
                    unsafe_allow_html=True)
        st.plotly_chart(L.pr_curves(curves, P), config=PLOT)
    with b, st.container(border=True):
        st.markdown(C.panel_title("Fraud found vs normal payments wrongly flagged",
                                  "Lines hugging the top-left corner are better"),
                    unsafe_allow_html=True)
        aucs = {k: v.get("roc_auc") for k, v in curves.items()}
        st.plotly_chart(L.roc_curves(roc, aucs, P), config=PLOT)

    with st.container(border=True):
        top_l, top_r = st.columns([4, 1.2])
        top_l.markdown(C.panel_title("If the team can only check so many", "How much fraud is found when staff "
                                     "review only the riskiest cases first"), unsafe_allow_html=True)
        lens = top_r.segmented_control("Measure", ["Cases", "Money"], default="Cases", key="cap_lens",
                                       label_visibility="collapsed")
        st.plotly_chart(L.capacity_chart(capacity, P, value=lens == "Money"), config=PLOT)

    c1, c2 = st.columns(2, gap="medium")
    if cal:
        with c1, st.container(border=True):
            st.markdown(C.panel_title("Do the scores match reality?", "Dots near the dotted line mean a score of "
                                      "X% really is fraud about X% of the time"), unsafe_allow_html=True)
            st.plotly_chart(L.calibration_plot(cal, P), config=PLOT)
    imp = ev.get("importance") or {}
    if imp:
        with (c2 if cal else c1), st.container(border=True):
            st.markdown(C.panel_title("What the AI pays attention to", "Longer bar = the AI does worse without "
                                      "this piece of information"), unsafe_allow_html=True)
            names = list(imp)
            pick = st.segmented_control("Model", names, default=names[-1] if len(names) > 1 else names[0],
                                        key="imp_model", label_visibility="collapsed")
            color = L.model_colors(P).get(pick or names[0], P.accent)
            st.plotly_chart(L.importance_bar(imp[pick or names[0]], P, color=color), config=PLOT)

    if controls:
        with st.container(border=True):
            st.markdown(C.panel_title("How good is each rule?", "Each rule checked on its own"),
                        unsafe_allow_html=True)
            t = pd.DataFrame(controls).drop(columns=["column"], errors="ignore")
            def pct(label):
                return st.column_config.ProgressColumn(label, format="percent", min_value=0, max_value=1)
            st.dataframe(t, hide_index=True, column_config={
                "label": "Rule", "flagged": st.column_config.NumberColumn("Alerts", format="localized"),
                "precision": pct("Alerts that were fraud"), "recall": pct("Fraud caught"),
                "value_recall": pct("Fraud money caught")})

    card = ctx.ds.root / "models" / "MODEL_CARD.md"
    if card.exists():
        with st.expander("For technical readers: the full model report", icon=":material/description:"):
            st.markdown(card.read_text(encoding="utf-8"))
