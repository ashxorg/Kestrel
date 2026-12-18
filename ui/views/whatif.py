"""What-if policy lab: move a lever, watch tiers, queue, precision/recall and analyst hours recompute."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import rules
from src import simulate as S
from src.paysim import simulate as MS
from ui import charts, theme
from ui import components as C
from ui.context import Ctx, guarded

PLOT = {"displaylogo": False}
RETAIL_DEFAULTS = {"w_rule": 0.70, "w_cont": 0.025, "w_high": 65, "w_crit": 85, "w_band": (9000, 10000), "w_mpc": 5}


def _delta(now, base, fmt: str, good_when_lower: bool = False) -> tuple[str | None, str]:
    if now is None or base is None:
        return None, "flat"
    if now == base:
        return "no change", "flat"
    diff = now - base
    better = diff < 0 if good_when_lower else diff > 0
    return format(diff, fmt), "up" if better else "down"


def _result_cards(ctx: Ctx, now: dict, base: dict, mpc: int) -> list[C.Kpi]:
    P = ctx.P
    q_d, q_dir = _delta(now["Priority queue"], base["Priority queue"], "+,", good_when_lower=True)
    h_d, h_dir = _delta(now["Hours saved"], base["Hours saved"], "+,.1f")
    cards = [C.Kpi("Priority queue", f"{now['Priority queue']:,}", "Critical + High cases", delta=q_d,
                   direction=q_dir, accent=P.tiers["Critical"])]
    for label in ("Triage precision", "Triage recall", "Triage F1"):
        if now.get(label) is None:
            cards.append(C.Kpi(label, "n/a", "needs ground-truth labels", accent=P.neutral))
            continue
        d = (now[label] - base[label]) * 100
        cards.append(C.Kpi(label, f"{now[label]:.3f}", f"baseline {base[label]:.3f}",
                           delta=f"{d:+.1f} pts" if abs(d) >= 0.05 else "no change",
                           direction="up" if d > 0.05 else "down" if d < -0.05 else "flat", accent=P.series[2]))
    cards += [C.Kpi("Queue vs rules", f"{now['Queue reduction %']:.1f}", f"vs {now['Rule alerts']:,} rule alerts",
                    unit="%", accent=P.tiers["Low"]),
              C.Kpi("Analyst hours saved", f"{now['Hours saved']:,.1f}", f"@ {mpc} min/case", unit="h", delta=h_d,
                    direction=h_dir, accent=P.tiers["High"])]
    return cards


def _tier_mix(now_tiers: dict, base_tiers: dict) -> None:
    mix = pd.DataFrame([{"Tier": f"{theme.TIER_GLYPHS[t]} {t}", "Baseline": base_tiers[t]["count"],
                         "Scenario": now_tiers[t]["count"], "Change": now_tiers[t]["count"] - base_tiers[t]["count"],
                         "Anomaly rate": now_tiers[t]["anomaly_rate"]} for t in theme.TIER_ORDER])
    st.dataframe(mix, hide_index=True, column_config={
        "Baseline": st.column_config.NumberColumn(format="localized"),
        "Scenario": st.column_config.NumberColumn(format="localized"),
        "Change": st.column_config.NumberColumn(format="%+d"),
        "Anomaly rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})


def _scenarios(ctx: Ctx, base: dict, now: dict) -> None:
    with st.container(border=True):
        st.markdown(C.panel_title("Scenario comparison", "Save lever settings to compare them side by side"),
                    unsafe_allow_html=True)
        saved = st.session_state.setdefault("scenarios", {}).setdefault(ctx.key, [])
        n1, n2, n3 = st.columns([3, 1.2, 1], vertical_alignment="bottom")
        name = n1.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", key="w_name", max_chars=40)
        if n2.button("Save scenario", icon=":material/bookmark_add:", type="primary", width="stretch"):
            saved.append({**now, "Scenario": (name or f"Scenario {len(saved) + 1}").strip()})
            st.toast("Scenario saved.", icon=":material/check:")
        if n3.button("Clear", icon=":material/delete_sweep:", width="stretch", disabled=not saved):
            saved.clear()
        table = pd.DataFrame([base, *saved])
        if saved:
            st.plotly_chart(charts.scenario_comparison(table, ctx.P), config=PLOT)
        pct = st.column_config.NumberColumn(format="%.3f")
        st.dataframe(table, hide_index=True, column_config={
            "Triage precision": pct, "Triage recall": pct, "Triage F1": pct, "Value recall": pct,
            "Contamination": st.column_config.NumberColumn(format="%.3f"),
            "Hours saved": st.column_config.NumberColumn(format="%.1f")})
        st.download_button("Download comparison (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="triage_scenarios.csv", mime="text/csv", icon=":material/download:",
                           disabled=not saved)


def _tradeoff(ctx: Ctx, scored: pd.DataFrame, high: float) -> None:
    with st.container(border=True):
        st.markdown(C.panel_title("Cut-off trade-off", "Precision, recall and workload for every High cut-off under "
                                  "the current levers (dotted line = selected)"), unsafe_allow_html=True)
        st.plotly_chart(charts.threshold_tradeoff(S.threshold_curve(scored), ctx.P, float(high)), config=PLOT)


# --------------------------------------------------------------------------- #
# Retail
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Re-running SQL controls for the new structuring band...", max_entries=12)
def _controls_for_band(key: str, low: float, high: float, _df: pd.DataFrame) -> pd.DataFrame:
    return S.rerun_controls(_df, rules.RuleConfig(structuring_low=low, structuring_high=high))


@st.cache_data(show_spinner=False, max_entries=8)
def _retail_baseline(key: str, _df: pd.DataFrame) -> dict:
    return S.simulate(_df, S.Scenario(name="Baseline (production)")).row()


def _retail(ctx: Ctx) -> None:
    df = ctx.frame
    if "ml_raw_score" not in df.columns:
        st.info("These outputs predate the simulator - re-run `python -m src.pipeline`.", icon=":material/info:")
        return
    for k, v in RETAIL_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    ctl, out = st.columns([1, 2.6], gap="medium")
    with ctl, st.container(border=True):
        st.markdown("**Policy levers**")
        rw = st.slider("Rule weight when a control fires", 0.0, 1.0, step=0.05, key="w_rule")
        cont = st.slider("Isolation Forest contamination", 0.005, 0.150, step=0.005, key="w_cont", format="%.3f")
        high = st.slider("High-tier cut-off", 40, 95, key="w_high")
        crit = st.slider("Critical-tier cut-off", 40, 100, key="w_crit")
        band = st.slider("Structuring band ($)", 5000, 10000, step=250, key="w_band")
        mpc = st.slider("Analyst minutes per case", 1, 30, key="w_mpc")
        st.button("Reset to production", icon=":material/restart_alt:", width="stretch",
                  on_click=lambda: st.session_state.update(RETAIL_DEFAULTS))
    notes = []
    if crit < high:
        notes.append(f"Critical cut-off raised to the High cut-off ({high}).")
        crit = high
    if band[0] >= band[1]:
        out.warning("The structuring band needs a lower bound below its upper bound.", icon=":material/warning:")
        return
    scen = S.Scenario(name="Current", rule_weight=float(rw), contamination=float(cont), high_threshold=float(high),
                      critical_threshold=float(crit), medium_threshold=min(40.0, float(high)),
                      structuring_low=float(band[0]), structuring_high=float(band[1]), minutes_per_case=int(mpc))
    override = _controls_for_band(ctx.key, scen.structuring_low, scen.structuring_high, df) if scen.band_changed() \
        else None
    res = S.simulate(df, scen, ruled_override=override)
    base, now = _retail_baseline(ctx.key, df), res.row()
    with out:
        st.markdown(C.kpi_bento(_result_cards(ctx, now, base, mpc)), unsafe_allow_html=True)
        for n in notes + res.notes:
            st.caption(f":material/info: {n}")
        _tradeoff(ctx, res.scored, high)
        _tier_mix(res.metrics["risk_tiers"], ctx.metrics["risk_tiers"])
    _scenarios(ctx, base, now)


# --------------------------------------------------------------------------- #
# Mobile money
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading the out-of-time test window...", max_entries=2)
def _whatif_frame(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["risk_tier"] = df["risk_tier"].astype(str)
    return df


@st.cache_data(show_spinner="Re-scoring 1M+ transactions...", max_entries=24)
def _mobile_run(key: str, scenario: MS.MobileScenario, gb_t: float, if_t: float | None, days: float,
                _df: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    res = MS.simulate_mobile(_df, scenario, gb_t, if_t, days)
    slim = res.scored[["triage_score", "ground_truth_anomaly"]] if "ground_truth_anomaly" in res.scored \
        else res.scored[["triage_score"]]
    return res.row(), res.metrics, slim


def _mobile(ctx: Ctx) -> None:
    path = ctx.ds.optional("whatif.parquet")
    if path is None:
        st.info("This run has no what-if slice - re-run the PaySim pipeline.", icon=":material/info:")
        return
    df = _whatif_frame(str(path), path.stat().st_mtime)
    cfg = ctx.metrics.get("config", {})
    gb_default = float(cfg.get("gb_threshold", 50.0))
    defaults = {"m_rule": 0.60, "m_ml": 0.90, "m_high": 65, "m_crit": 85, "m_large": 200_000, "m_fan": 3,
                "m_gb": round(gb_default, 1), "m_mpc": 5}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    ctl, out = st.columns([1, 2.6], gap="medium")
    with ctl, st.container(border=True):
        st.markdown("**Policy levers**")
        rw = st.slider("Rule weight when a control fires", 0.0, 1.0, step=0.05, key="m_rule")
        mlw = st.slider("Weight for model-only escalations", 0.0, 1.0, step=0.05, key="m_ml")
        high = st.slider("High-tier cut-off", 30, 95, key="m_high")
        crit = st.slider("Critical-tier cut-off", 30, 100, key="m_crit")
        large = st.select_slider("Large-transfer threshold ($)", [50_000, 100_000, 200_000, 500_000, 1_000_000,
                                                                  2_000_000, 5_000_000], key="m_large",
                                 format_func=lambda v: f"${v:,.0f}")
        fan = st.slider("Mule fan-in minimum (24h)", 2, 12, key="m_fan")
        gb = st.slider("Fraud-model alert threshold", 1.0, 99.0, step=0.5, key="m_gb",
                       help=f"Default {gb_default:.2f} was chosen on the validation window (best F1).")
        mpc = st.slider("Analyst minutes per case", 1, 30, key="m_mpc")
        st.button("Reset to production", icon=":material/restart_alt:", width="stretch",
                  on_click=lambda: st.session_state.update(defaults))
    notes = []
    if crit < high:
        notes.append(f"Critical cut-off raised to the High cut-off ({high}).")
        crit = high
    days = float(ctx.queue.get("cycle_days", 1.0))
    if_t = cfg.get("if_threshold")
    base_s = MS.MobileScenario(name="Baseline (production)", gb_threshold=gb_default)
    scen = MS.MobileScenario(name="Current", rule_weight=float(rw), ml_only_weight=float(mlw),
                             high_threshold=float(high), critical_threshold=float(crit),
                             medium_threshold=min(40.0, float(high)), large_transfer_threshold=float(large),
                             fan_in_min=int(fan), gb_threshold=float(gb), minutes_per_case=int(mpc))
    base, _, _ = _mobile_run(ctx.key, base_s, gb_default, if_t, days, df)
    now, metrics, scored = _mobile_run(ctx.key, scen, gb_default, if_t, days, df)
    with out:
        st.caption(f":material/science: Simulated on the out-of-time test window ({len(df):,} transactions, "
                   f"{days:g} days). Models are not refit; controls and tiers are recomputed.")
        st.markdown(C.kpi_bento(_result_cards(ctx, now, base, mpc)), unsafe_allow_html=True)
        for n in notes:
            st.caption(f":material/info: {n}")
        _tradeoff(ctx, scored, high)
        base_tiers = _mobile_run(ctx.key, base_s, gb_default, if_t, days, df)[1]["risk_tiers"]
        _tier_mix(metrics["risk_tiers"], base_tiers)
        comp = pd.DataFrame(metrics["comparison"])
        st.dataframe(comp, hide_index=True, column_config={
            "approach": "Approach",
            **{c: st.column_config.NumberColumn(c.replace("_", " ").capitalize(), format="%.3f")
               for c in ("precision", "recall", "f1", "value_recall")},
            **{c: st.column_config.NumberColumn(c.replace("_", " ").capitalize(), format="localized")
               for c in ("flagged", "true_positives", "false_positives")}})
    _scenarios(ctx, base, now)


@guarded("What-If")
def render(ctx: Ctx) -> None:
    st.markdown(C.page_hero("What-if policy lab",
                            "Move a policy lever and tiers, queue size, precision/recall and analyst hours recompute "
                            "instantly. Models are re-thresholded on stored scores, never refit, so every scenario is "
                            "reproducible.", kicker="Decision support"), unsafe_allow_html=True)
    if ctx.pack.key == "mobile_money":
        _mobile(ctx)
    else:
        _retail(ctx)
