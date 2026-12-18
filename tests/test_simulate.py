"""What-if simulator: baseline fidelity, lever monotonicity and validation."""

import numpy as np
import pytest

from src import simulate as S


def _strip(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "generated_at"}


class TestBaseline:
    def test_default_scenario_reproduces_pipeline_exactly(self, scored, metrics):
        res = S.simulate(scored, S.Scenario())
        assert _strip(res.metrics) == _strip(metrics)
        assert (res.scored["risk_tier"].to_numpy() == scored["risk_tier"].to_numpy()).all()
        assert (res.scored["is_exception"].to_numpy() == scored["is_exception"].to_numpy()).all()

    def test_input_is_not_mutated(self, scored):
        before = scored["triage_score"].copy()
        S.simulate(scored, S.Scenario(rule_weight=0.2, high_threshold=50))
        assert scored["triage_score"].equals(before)

    def test_deterministic(self, scored):
        a = S.simulate(scored, S.Scenario(rule_weight=0.5, contamination=0.04)).row()
        b = S.simulate(scored, S.Scenario(rule_weight=0.5, contamination=0.04)).row()
        assert a == b


class TestLevers:
    def test_lower_high_cutoff_grows_queue_and_recall(self, scored):
        strict = S.simulate(scored, S.Scenario(high_threshold=80, critical_threshold=90)).row()
        loose = S.simulate(scored, S.Scenario(high_threshold=50)).row()
        assert loose["Priority queue"] > strict["Priority queue"]
        assert loose["Triage recall"] >= strict["Triage recall"]

    def test_contamination_changes_if_flag_count(self, scored):
        n = len(scored)
        res = S.simulate(scored, S.Scenario(contamination=0.05))
        assert abs(res.row()["IF flagged"] - 0.05 * n) <= 2
        assert res.row()["Priority queue"] == S.simulate(scored, S.Scenario()).row()["Priority queue"]

    def test_minutes_per_case_scales_hours_linearly(self, scored):
        h5 = S.simulate(scored, S.Scenario(minutes_per_case=5)).row()["Hours saved"]
        h10 = S.simulate(scored, S.Scenario(minutes_per_case=10)).row()["Hours saved"]
        assert h10 == pytest.approx(2 * h5, abs=0.02)

    def test_narrower_structuring_band_reruns_controls(self, scored):
        res = S.simulate(scored, S.Scenario(structuring_low=9_500))
        assert res.notes and "re-run" in res.notes[0]
        assert res.scored["rule_structuring"].sum() < scored["rule_structuring"].sum()
        hits = res.scored[res.scored["rule_structuring"] == 1]
        assert hits.empty or (hits["near_ctr_peak_24h"] >= 3).all()

    def test_rerun_controls_with_default_band_is_identity(self, scored):
        out = S.rerun_controls(scored, S.DEFAULT_RULES)
        for col in ("rule_flag", "rule_structuring", "rule_velocity_spike", "rule_amount_outlier"):
            assert (out[col].to_numpy() == scored.reset_index(drop=True)[col].to_numpy()).all()


class TestValidationAndCurve:
    @pytest.mark.parametrize("kwargs", [
        {"rule_weight": 1.5}, {"contamination": 0}, {"high_threshold": 90, "critical_threshold": 80},
        {"structuring_low": 10_000, "structuring_high": 9_000},
    ])
    def test_invalid_scenarios_rejected(self, scored, kwargs):
        with pytest.raises(ValueError):
            S.simulate(scored, S.Scenario(**kwargs))

    def test_requires_raw_score(self, scored):
        with pytest.raises(ValueError, match="ml_raw_score"):
            S.simulate(scored.drop(columns="ml_raw_score"), S.Scenario())

    def test_threshold_curve_is_monotone(self, scored):
        curve = S.threshold_curve(scored, np.arange(30, 96, 5))
        assert curve["queue"].is_monotonic_decreasing
        assert curve["recall"].dropna().is_monotonic_decreasing
        row = curve[curve["threshold"] == 65].iloc[0]
        assert row["queue"] == int(scored["priority_flag"].sum())

    def test_threshold_curve_without_labels(self, scored):
        curve = S.threshold_curve(scored.drop(columns=["ground_truth_anomaly"]))
        assert curve["precision"].isna().all() and (curve["queue"] > 0).any()
