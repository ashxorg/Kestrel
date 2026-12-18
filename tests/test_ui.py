"""UI layer: filters, chart builders, feature signals and HTML safety (no browser needed)."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from ui import charts, theme
from ui import components as C
from ui.filters import ML_ONLY, Filters, apply_filters


@pytest.fixture(scope="module", params=["dark", "light"])
def pal(request):
    return theme.palette(request.param)


class TestFilters:
    def test_default_view_is_exceptions_sorted_by_triage(self, scored):
        view = apply_filters(scored, Filters())
        assert (view["is_exception"] == 1).all()
        assert set(view["risk_tier"]) <= {"Critical", "High", "Medium"}
        assert view["triage_score"].is_monotonic_decreasing

    def test_empty_tier_selection_means_all_tiers(self, scored):
        assert len(apply_filters(scored, Filters(tiers=[]))) == int(scored["is_exception"].sum())

    def test_rule_filters_match_any(self, scored):
        both = apply_filters(scored, Filters(tiers=[], rules=["Velocity", "Structuring"]))
        assert ((both["rule_velocity_spike"] == 1) | (both["rule_structuring"] == 1)).all()
        assert len(both) >= len(apply_filters(scored, Filters(tiers=[], rules=["Velocity"])))

    def test_ml_only(self, scored):
        v = apply_filters(scored, Filters(tiers=[], rules=[ML_ONLY]))
        assert len(v) and (v["rule_flag"] == 0).all() and (v["ml_flag"] == 1).all()

    def test_account_query_is_literal_not_regex(self, scored):
        assert apply_filters(scored, Filters(account_query="ACC.*")).empty
        acct = scored.loc[scored["is_exception"] == 1, "account_id"].iloc[0]
        v = apply_filters(scored, Filters(tiers=[], account_query=acct.lower()))
        assert len(v) and (v["account_id"] == acct).all()

    def test_impossible_filter_returns_empty_frame(self, scored):
        v = apply_filters(scored, Filters(min_score=101))
        assert v.empty and list(v.columns) == list(scored.columns)


class TestCharts:
    def test_all_builders_return_figures(self, scored, metrics, pal):
        view = apply_filters(scored, Filters())
        acct = scored[scored["account_id"] == view.iloc[0]["account_id"]]
        figs = [
            charts.scatter_amount_vs_ml(view, pal, highlight={view.iloc[0]["txn_id"]}),
            charts.rule_breakdown(view, pal),
            charts.rule_overlap_heatmap(view, pal),
            charts.anomaly_pulse(view, pal, "D"),
            charts.anomaly_pulse(view, pal, "h"),
            charts.benchmark_chart(metrics, pal),
            charts.account_timeline(acct, pal, view.iloc[0]["txn_id"]),
            charts.feature_signal_bar(charts.feature_signals(view.iloc[0], scored), pal),
        ]
        for fig in figs:
            assert isinstance(fig, go.Figure) and fig.data
            fig.to_json()  # serialisable for the browser

    def test_scatter_carries_txn_id_for_selection_sync(self, scored, pal):
        view = apply_filters(scored, Filters())
        fig = charts.scatter_amount_vs_ml(view, pal)
        ids = {cd[0] for tr in fig.data if tr.customdata is not None for cd in tr.customdata}
        assert ids and ids <= set(view["txn_id"])

    def test_scatter_tiers_use_distinct_symbols(self, scored, pal):
        fig = charts.scatter_amount_vs_ml(apply_filters(scored, Filters(tiers=[])), pal)
        symbols = {tr.marker.symbol for tr in fig.data if tr.name in theme.TIER_ORDER}
        assert len(symbols) == len({tr.name for tr in fig.data if tr.name in theme.TIER_ORDER})

    def test_feature_signals_are_percentiles(self, scored):
        row = scored.sort_values("triage_score").iloc[-1]
        sig = charts.feature_signals(row, scored)
        assert len(sig) >= 5
        assert sig.select_dtypes("number").iloc[:, 0].between(0, 100).all()


class TestComponents:
    def test_html_is_escaped(self):
        evil = "<script>alert(1)</script>"
        out = C.kpi_bento([C.Kpi(evil, evil, evil, delta=evil)]) + C.reason_box(evil) + C.chips([evil])
        out += C.header(evil, evil, [(evil, "")]) + C.panel_title(evil, evil) + C.empty_state(evil)
        assert "<script>" not in out and "&lt;script&gt;" in out

    def test_unknown_tier_badge_does_not_crash(self):
        assert "Unknown" in C.tier_badge("Unknown")

    def test_palettes_cover_every_tier(self):
        for mode in ("dark", "light"):
            p = theme.palette(mode)
            assert set(p.tiers) == set(theme.TIER_ORDER)
            assert "--" in theme.css(p)
        assert theme.palette("nonsense").mode == "dark"


class TestPhase4Charts:
    def test_threshold_tradeoff_and_scenarios(self, scored, pal):
        from src import simulate as S
        res = S.simulate(scored, S.Scenario())
        fig = charts.threshold_tradeoff(S.threshold_curve(res.scored), pal, 65)
        assert len(fig.data) == 3
        rows = pd.DataFrame([res.row(), {**res.row(), "Scenario": "B", "Triage recall": None}])
        assert charts.scenario_comparison(rows, pal).data

    def test_top_accounts_bar(self, scored, pal):
        from src.query_engine import run_query
        res = run_query(scored, "top 10 accounts by velocity spikes")
        fig = charts.top_accounts_bar(res.frame, "velocity_spikes", "Velocity spikes", pal)
        assert list(fig.data[0].y)[-1] == res.frame.iloc[0]["account_id"]
