"""Model Lab: evaluation design, confidence intervals, PR/ROC, capacity, calibration, importance, model card."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import evaluation as E
from src.paysim.transform import BASE_TIMESTAMP
from ui import components as C
from ui import lab_charts as L
from ui.context import Ctx, guarded

PLOT = {"displaylogo": False}


@st.cache_data(show_spinner="Computing evaluation curves...", max_entries=6)
def _computed_eval(key: str, _frame: pd.DataFrame, score_col: str, rule_labels: dict) -> dict:
    """Evaluation for datasets scored without the offline pipeline (retail demo, uploads)."""
    f = _frame
    y, amt = f["ground_truth_anomaly"].to_numpy(int), f["amount"].to_numpy(float)
    scores = {"Combined Triage": f["triage_score"], "Isolation Forest": f[score_col]}
    comparison = []
    for name, col in (("Static SQL Rules", "rule_flag"), ("Isolation Forest", "ml_flag"),
                      ("Combined Triage", "priority_flag")):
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
        row = {"Approach": r["approach"], "Flagged": r.get("flagged")}
        for m in ("precision", "recall", "f1"):
            ci = r.get(f"{m}_ci")
            row[m.title() if m != "f1" else "F1"] = r[m]
            row[f"{m.upper() if m == 'f1' else m.title()} 95% CI"] = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "-"
        row["Value recall"] = r.get("value_recall")
        rows.append(row)
    return pd.DataFrame(rows)


@guarded("Model Lab")
def render(ctx: Ctx) -> None:
    P = ctx.P
    ev = ctx.metrics.get("evaluation") or {}
    st.markdown(C.page_hero("Model lab",
                            "How well each approach actually works, with uncertainty: precision/recall with bootstrap "
                            "intervals, ranking curves, review-capacity trade-offs, calibration and what drives the "
                            "models.", kicker="Data science"), unsafe_allow_html=True)
    if not ctx.has_labels:
        st.markdown(C.empty_state("This dataset has no ground-truth labels, so model quality cannot be measured. "
                                  "Pick a labelled dataset in the sidebar."), unsafe_allow_html=True)
        return

    if ev.get("curves"):
        comparison, curves, roc, capacity = ctx.metrics["comparison"], ev["curves"], ev.get("roc", {}), ev["capacity"]
        controls = ctx.metrics.get("controls", [])
    else:
        computed = _computed_eval(ctx.key, ctx.frame, "ml_anomaly_score", ctx.pack.rule_labels)
        comparison, curves, roc, capacity = (computed["comparison"], computed["curves"], computed["roc"],
                                             computed["capacity"])
        controls = computed["controls"]
        st.caption(":material/info: Computed on the full scored dataset (in-sample: the Isolation Forest is "
                   "unsupervised and the rules are fixed). The PaySim run adds an out-of-time test window.")

    # ---- findings -------------------------------------------------------------
    cards = []
    ab = ev.get("ablation")
    if ab:
        cards.append(C.insight("Label leakage, measured",
                               f"PR-AUC {ab['full_model']['average_precision']:.4f} with balance fields vs "
                               f"{ab['behaviour_only']['average_precision']:.4f} without. "
                               "The account-drain control alone "
                               f"has precision {ab['drain_rule_alone']['precision']:.2f} and recall "
                               f"{ab['drain_rule_alone']['recall']:.2f}: a simulator artefact, not skill.", "warn"))
    if ev.get("prior_shift"):
        sp = ev["split"]
        cards.append(C.insight("Out-of-time and prior shift",
                               f"Trained on days {sp['train']['days'][0]:g}-{sp['train']['days'][1]:g}, "
                               "thresholds set on "
                               f"days {sp['valid']['days'][0]:g}-{sp['valid']['days'][1]:g}, tested on days "
                               f"{sp['test']['days'][0]:g}-{sp['test']['days'][1]:g}. Fraud prevalence is "
                               f"{ev['prior_shift']:.1f}x higher in the test window.", "accent"))
    cal = ev.get("calibration", {}).get("test")
    if cal:
        cards.append(C.insight("Calibrated probabilities",
                               f"Brier score {cal['brier']:.5f} on the test window. Negative down-sampling is undone "
                               "with a prior correction, so scores read as fraud probabilities.", "good"))
    best = max((c for c in curves.values() if c.get("average_precision") is not None),
               key=lambda c: c["average_precision"], default=None)
    if best and len(cards) < 3:
        name = next(k for k, v in curves.items() if v is best)
        cards.append(C.insight("Best ranking model", f"{name}: average precision {best['average_precision']:.3f}, "
                               f"ROC-AUC {best['roc_auc']:.3f}.", "good"))
    if cards:
        st.markdown('<div class="insights">' + "".join(cards[:3]) + "</div>", unsafe_allow_html=True)

    # ---- evaluation design ----------------------------------------------------
    if ev.get("split") and ctx.hourly is not None:
        with st.container(border=True):
            st.markdown(C.panel_title("Evaluation design", "Time-ordered split · no shuffling · nothing from the test "
                                      "window touches training or threshold selection"), unsafe_allow_html=True)
            a, b = st.columns([3, 1.3], gap="medium")
            a.plotly_chart(L.split_timeline(ctx.hourly, ev["split"], P, pd.Timestamp(BASE_TIMESTAMP)), config=PLOT)
            cfg = ctx.metrics.get("config", {})
            rows = [(k.title() if k != "valid" else "Validation",
                     f"{v['rows']:,} rows · {v['frauds']:,} fraud")
                    for k, v in sorted(ev["split"].items(), key=lambda kv: kv[1]["steps"][0])]
            rows += [("Negative sampling", f"{cfg.get('negative_sample_rate', 0):.0%} + prior correction"),
                     ("Fraud-model threshold", f"{cfg.get('gb_threshold', 0):.2f} (best F1 on validation)"),
                     ("Behaviour threshold", f"{cfg.get('behaviour_threshold', 0):.2f} (validation)"),
                     ("Intervals", "2,000 bootstrap resamples")]
            b.markdown(C.stat_rows(rows), unsafe_allow_html=True)

    # ---- intervals ---------------------------------------------------------------
    with st.container(border=True):
        st.markdown(C.panel_title("Precision and recall with 95% confidence intervals",
                                  "Bootstrap over the evaluation set · a wide bar means the estimate is uncertain"),
                    unsafe_allow_html=True)
        st.plotly_chart(L.ci_forest(comparison, P), config=PLOT)
        st.dataframe(_ci_table(comparison), hide_index=True, column_config={
            **{c: st.column_config.NumberColumn(format="%.3f") for c in ("Precision", "Recall", "F1")},
            "Flagged": st.column_config.NumberColumn(format="localized"),
            "Value recall": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})

    # ---- curves -----------------------------------------------------------------------
    a, b = st.columns(2, gap="medium")
    with a, st.container(border=True):
        st.markdown(C.panel_title("Precision-recall curves", "The right lens for rare-event detection"),
                    unsafe_allow_html=True)
        st.plotly_chart(L.pr_curves(curves, P), config=PLOT)
    with b, st.container(border=True):
        st.markdown(C.panel_title("ROC curves", "Log-scaled false-positive rate: the region analysts live in"),
                    unsafe_allow_html=True)
        aucs = {k: v.get("roc_auc") for k, v in curves.items()}
        st.plotly_chart(L.roc_curves(roc, aucs, P), config=PLOT)

    with st.container(border=True):
        top_l, top_r = st.columns([4, 1.2])
        top_l.markdown(C.panel_title("Review capacity", "If the team can only review the top K alerts, how much fraud "
                                     "is caught? Ranked by each model's score"), unsafe_allow_html=True)
        lens = top_r.segmented_control("Measure", ["Cases", "Value"], default="Cases", key="cap_lens",
                                       label_visibility="collapsed")
        st.plotly_chart(L.capacity_chart(capacity, P, value=lens == "Value"), config=PLOT)

    c1, c2 = st.columns(2, gap="medium")
    if cal:
        with c1, st.container(border=True):
            st.markdown(C.panel_title("Calibration (reliability)", f"Test window · Brier {cal['brier']:.5f}"
                                      + (f" · validation Brier {ev['calibration']['validation']['brier']:.5f}"
                                         if ev["calibration"].get("validation") else "")), unsafe_allow_html=True)
            st.plotly_chart(L.calibration_plot(cal, P), config=PLOT)
    imp = ev.get("importance") or {}
    if imp:
        with (c2 if cal else c1), st.container(border=True):
            st.markdown(C.panel_title("Permutation importance", "Drop in average precision when one feature is "
                                      "shuffled (positives + 60k negatives, 3 repeats)"), unsafe_allow_html=True)
            names = list(imp)
            pick = st.segmented_control("Model", names, default=names[-1] if len(names) > 1 else names[0],
                                        key="imp_model", label_visibility="collapsed")
            color = L.model_colors(P).get(pick or names[0], P.accent)
            st.plotly_chart(L.importance_bar(imp[pick or names[0]], P, color=color), config=PLOT)

    if controls:
        with st.container(border=True):
            st.markdown(C.panel_title("Control effectiveness", "Each SQL control measured on its own"),
                        unsafe_allow_html=True)
            t = pd.DataFrame(controls).drop(columns=["column"], errors="ignore")
            def pct(label):
                return st.column_config.ProgressColumn(label, format="percent", min_value=0, max_value=1)
            st.dataframe(t, hide_index=True, column_config={
                "label": "Control", "flagged": st.column_config.NumberColumn("Alerts", format="localized"),
                "precision": pct("Precision"), "recall": pct("Recall"), "value_recall": pct("Value recall")})

    card = ctx.ds.root / "models" / "MODEL_CARD.md"
    if card.exists():
        with st.expander("Model card", icon=":material/description:"):
            st.markdown(card.read_text(encoding="utf-8"))
