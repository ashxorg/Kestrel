"""Try Changes: move a setting, watch risk levels, workload, accuracy and staff hours recompute."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import rules
from src import simulate as S
from src.paysim import simulate as MS
from ui import charts, theme
from ui import components as C
from ui.context import Ctx, guarded

# Friendly names for the simulator's result columns (the keys themselves stay stable for tests and exports).
SHOW = {"Scenario": "Scenario", "Rule weight": "Weight on rules", "Contamination": "Unusual-activity share",
        "High cut-off": "High risk from", "Structuring band": "Split-payment range", "Min / case": "Minutes per case",
        "Large transfer $": "Large transfer from $", "Fan-in min": "Money-mule minimum",
        "Critical": "Critical cases", "High": "High cases", "Priority queue": "Cases to review",
        "Rule alerts": "Rule alerts", "Triage precision": "Alerts that were fraud", "Triage recall": "Fraud caught",
        "Triage F1": "Overall score", "IF flagged": "Unusual activity flagged", "Value recall": "Fraud money caught",
        "Queue reduction %": "Fewer cases than rules (%)", "Hours saved": "Staff hours saved"}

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
    cards = [C.Kpi("Cases to review", f"{now['Priority queue']:,}", "Critical + High", delta=q_d,
                   direction=q_dir, accent=P.tiers["Critical"])]
    for label in ("Triage precision", "Triage recall"):
        if now.get(label) is None:
            cards.append(C.Kpi(SHOW[label], "n/a", "needs data with known fraud", accent=P.neutral))
            continue
        d = (now[label] - base[label]) * 100
        cards.append(C.Kpi(SHOW[label], f"{now[label] * 100:.1f}", f"before: {base[label]:.1%}", unit="%",
                           delta=f"{d:+.1f} points" if abs(d) >= 0.05 else "no change",
                           direction="up" if d > 0.05 else "down" if d < -0.05 else "flat", accent=P.series[2]))
    cards += [C.Kpi("Fewer cases than rules", f"{now['Queue reduction %']:.1f}",
                    f"rules alone raise {now['Rule alerts']:,}", unit="%", accent=P.tiers["Low"]),
              C.Kpi("Staff hours saved", f"{now['Hours saved']:,.0f}", f"at {mpc} min per case", unit="h", delta=h_d,
                    direction=h_dir, accent=P.tiers["High"])]
    return cards


def _tier_mix(now_tiers: dict, base_tiers: dict) -> None:
    mix = pd.DataFrame([{"Risk level": f"{theme.TIER_GLYPHS[t]} {t}", "Before": base_tiers[t]["count"],
                         "After your changes": now_tiers[t]["count"],
                         "Change": now_tiers[t]["count"] - base_tiers[t]["count"],
                         "Share that is fraud": now_tiers[t]["anomaly_rate"]} for t in theme.TIER_ORDER])
    st.dataframe(mix, hide_index=True, column_config={
        "Before": st.column_config.NumberColumn(format="localized"),
        "After your changes": st.column_config.NumberColumn(format="localized"),
        "Change": st.column_config.NumberColumn(format="%+d"),
        "Share that is fraud": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})


def _scenarios(ctx: Ctx, base: dict, now: dict) -> None:
    with st.container(border=True):
        st.markdown(C.panel_title("Compare your ideas", "Save your settings to compare them side by side"),
                    unsafe_allow_html=True)
        saved = st.session_state.setdefault("scenarios", {}).setdefault(ctx.key, [])
        n1, n2, n3 = st.columns([3, 1.2, 1], vertical_alignment="bottom")
        name = n1.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", key="w_name", max_chars=40)
        if n2.button("Save", icon=":material/bookmark_add:", type="primary", width="stretch"):
            saved.append({**now, "Scenario": (name or f"Scenario {len(saved) + 1}").strip()})
            st.toast("Saved.", icon=":material/check:")
        if n3.button("Clear", icon=":material/delete_sweep:", width="stretch", disabled=not saved):
            saved.clear()
        table = pd.DataFrame([base, *saved])
        if saved:
            st.plotly_chart(charts.scenario_comparison(table, ctx.P), config=PLOT)
        pct = st.column_config.NumberColumn(format="percent")
        st.dataframe(table.rename(columns=SHOW), hide_index=True, column_config={
            SHOW["Triage precision"]: pct, SHOW["Triage recall"]: pct, SHOW["Value recall"]: pct,
            SHOW["Triage F1"]: st.column_config.NumberColumn(format="%.2f"),
            SHOW["Contamination"]: st.column_config.NumberColumn(format="%.3f"),
            SHOW["Hours saved"]: st.column_config.NumberColumn(format="%.1f")})
        st.download_button("Download comparison (CSV)", table.rename(columns=SHOW).to_csv(index=False).encode("utf-8"),
                           file_name="triage_scenarios.csv", mime="text/csv", icon=":material/download:",
                           disabled=not saved)


def _tradeoff(ctx: Ctx, scored: pd.DataFrame, high: float) -> None:
    with st.container(border=True):
        st.markdown(C.panel_title("Where to draw the line", "Accuracy, fraud caught and workload for every possible "
                                  "\"High risk from\" setting (dotted line = your choice)"), unsafe_allow_html=True)
        st.plotly_chart(charts.threshold_tradeoff(S.threshold_curve(scored), ctx.P, float(high)), config=PLOT)


# --------------------------------------------------------------------------- #
# Retail
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Re-checking the split-payment rule with your range...", max_entries=12)
def _controls_for_band(key: str, low: float, high: float, _df: pd.DataFrame) -> pd.DataFrame:
    return S.rerun_controls(_df, rules.RuleConfig(structuring_low=low, structuring_high=high))


@st.cache_data(show_spinner=False, max_entries=8)
def _retail_baseline(key: str, _df: pd.DataFrame) -> dict:
    return S.simulate(_df, S.Scenario(name="Original settings")).row()


def _retail(ctx: Ctx) -> None:
    df = ctx.frame
    if "ml_raw_score" not in df.columns:
        st.info("This data was prepared with an older version. Run `python -m src.pipeline` again.",
                icon=":material/info:")
        return
    for k, v in RETAIL_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    ctl, out = st.columns([1, 2.6], gap="medium")
    with ctl, st.container(border=True):
        st.markdown("**Settings**")
        rw = st.slider("How much rules count (vs AI)", 0.0, 1.0, step=0.05, key="w_rule",
                       help="When a rule is broken, how much of the risk score comes from the rule.")
        cont = st.slider("Share of payments the AI calls unusual", 0.005, 0.150, step=0.005, key="w_cont",
                         format="%.3f")
        high = st.slider("High risk starts at score", 40, 95, key="w_high")
        crit = st.slider("Critical risk starts at score", 40, 100, key="w_crit")
        band = st.slider("Split-payment range ($)", 5000, 10000, step=250, key="w_band",
                         help="Payments in this range count towards the split-payments rule.")
        mpc = st.slider("Minutes to review one case", 1, 30, key="w_mpc")
        st.button("Back to original settings", icon=":material/restart_alt:", width="stretch",
                  on_click=lambda: st.session_state.update(RETAIL_DEFAULTS))
    notes = []
    if crit < high:
        notes.append(f"Critical can't start below High, so it was moved up to {high}.")
        crit = high
    if band[0] >= band[1]:
        out.warning("The lower end of the split-payment range must be below the upper end.", icon=":material/warning:")
        return
    scen = S.Scenario(name="Your changes", rule_weight=float(rw), contamination=float(cont), high_threshold=float(high),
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
@st.cache_data(show_spinner="Loading the test days...", max_entries=2)
def _whatif_frame(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["risk_tier"] = df["risk_tier"].astype(str)
    return df


@st.cache_data(show_spinner="Re-checking over a million payments...", max_entries=24)
def _mobile_run(key: str, scenario: MS.MobileScenario, gb_t: float, if_t: float | None, days: float,
                _df: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    res = MS.simulate_mobile(_df, scenario, gb_t, if_t, days)
    slim = res.scored[["triage_score", "ground_truth_anomaly"]] if "ground_truth_anomaly" in res.scored \
        else res.scored[["triage_score"]]
    return res.row(), res.metrics, slim


def _mobile(ctx: Ctx) -> None:
    path = ctx.ds.optional("whatif.parquet")
    if path is None:
        st.info("This data is missing the test days. Prepare the PaySim data again.", icon=":material/info:")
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
        st.markdown("**Settings**")
        rw = st.slider("How much rules count (vs AI)", 0.0, 1.0, step=0.05, key="m_rule",
                       help="When a rule is broken, how much of the risk score comes from the rule.")
        mlw = st.slider("How much the AI counts alone", 0.0, 1.0, step=0.05, key="m_ml",
                        help="When no rule is broken, the risk score is this share of the AI score.")
        high = st.slider("High risk starts at score", 30, 95, key="m_high")
        crit = st.slider("Critical risk starts at score", 30, 100, key="m_crit")
        large = st.select_slider("A large transfer starts at", [50_000, 100_000, 200_000, 500_000, 1_000_000,
                                                                  2_000_000, 5_000_000], key="m_large",
                                 format_func=lambda v: f"${v:,.0f}")
        fan = st.slider("Money-mule alert: payments received in 24 hours", 2, 12, key="m_fan")
        gb = st.slider("AI raises an alert at score", 1.0, 99.0, step=0.5, key="m_gb",
                       help=f"The original setting ({gb_default:.0f}) was picked on the tuning days.")
        mpc = st.slider("Minutes to review one case", 1, 30, key="m_mpc")
        st.button("Back to original settings", icon=":material/restart_alt:", width="stretch",
                  on_click=lambda: st.session_state.update(defaults))
    notes = []
    if crit < high:
        notes.append(f"Critical can't start below High, so it was moved up to {high}.")
        crit = high
    days = float(ctx.queue.get("cycle_days", 1.0))
    if_t = cfg.get("if_threshold")
    base_s = MS.MobileScenario(name="Original settings", gb_threshold=gb_default)
    scen = MS.MobileScenario(name="Your changes", rule_weight=float(rw), ml_only_weight=float(mlw),
                             high_threshold=float(high), critical_threshold=float(crit),
                             medium_threshold=min(40.0, float(high)), large_transfer_threshold=float(large),
                             fan_in_min=int(fan), gb_threshold=float(gb), minutes_per_case=int(mpc))
    base, _, _ = _mobile_run(ctx.key, base_s, gb_default, if_t, days, df)
    now, metrics, scored = _mobile_run(ctx.key, scen, gb_default, if_t, days, df)
    with out:
        st.caption(f":material/science: Tried out on the {days:g} test days ({len(df):,} payments). The AI is not "
                   "retrained; rules and risk levels are simply re-worked with your settings.")
        st.markdown(C.kpi_bento(_result_cards(ctx, now, base, mpc)), unsafe_allow_html=True)
        for n in notes:
            st.caption(f":material/info: {n}")
        _tradeoff(ctx, scored, high)
        base_tiers = _mobile_run(ctx.key, base_s, gb_default, if_t, days, df)[1]["risk_tiers"]
        _tier_mix(metrics["risk_tiers"], base_tiers)
        comp = pd.DataFrame(metrics["comparison"])
        keep = [c for c in ("approach", "flagged", "precision", "recall", "value_recall", "true_positives",
                            "false_positives") if c in comp]
        st.dataframe(comp[keep], hide_index=True, column_config={
            "approach": "Approach", "flagged": st.column_config.NumberColumn("Alerts", format="localized"),
            "precision": st.column_config.NumberColumn("Alerts that were fraud", format="percent"),
            "recall": st.column_config.NumberColumn("Fraud caught", format="percent"),
            "value_recall": st.column_config.NumberColumn("Fraud money caught", format="percent"),
            "true_positives": st.column_config.NumberColumn("Real fraud", format="localized"),
            "false_positives": st.column_config.NumberColumn("False alarms", format="localized")})
    _scenarios(ctx, base, now)


@guarded("Try Changes")
def render(ctx: Ctx) -> None:
    st.markdown(C.page_hero("Try changes safely",
                            "Move a setting and instantly see what would happen: how many cases staff would review, "
                            "how much fraud would be caught, and how many hours it takes - before changing anything "
                            "for real.", kicker="What if?"), unsafe_allow_html=True)
    if ctx.pack.key == "mobile_money":
        _mobile(ctx)
    else:
        _retail(ctx)
