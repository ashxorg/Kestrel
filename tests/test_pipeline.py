"""
Test suite for the Bank Transaction Anomaly & Control-Testing Engine.

Covers
  * synthetic data schema, volume, determinism and label integrity
  * each DuckDB SQL control on hand-crafted edge cases (fires / does not fire)
  * SQL controls catching the injected anomalies in the full dataset
  * ML + triage score bounds (0-100), risk-tier validity and consistency
  * audit rationale coverage and non-empty pipeline outputs / metrics
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import generate_data, model, rules
from tests.helpers import make_txns as _txns

EXPECTED_COLUMNS = [
    "txn_id", "account_id", "timestamp", "amount", "merchant_category", "country",
    "channel", "is_foreign", "ground_truth_anomaly", "anomaly_type",
]


def _flags(df: pd.DataFrame, col: str) -> list[int]:
    return rules.apply_rules(df).sort_values("txn_id")[col].astype(int).tolist()


# --------------------------------------------------------------------------- #
# 1. Data schema & integrity
# --------------------------------------------------------------------------- #
class TestDataSchema:
    def test_columns_and_volume(self, transactions):
        assert list(transactions.columns) == EXPECTED_COLUMNS
        assert len(transactions) == generate_data.N_TXNS == 50_000
        assert transactions["account_id"].nunique() == generate_data.N_ACCOUNTS == 1_000

    def test_dtypes(self, transactions):
        assert pd.api.types.is_datetime64_any_dtype(transactions["timestamp"])
        assert pd.api.types.is_float_dtype(transactions["amount"])
        for col in ["is_foreign", "ground_truth_anomaly"]:
            assert set(transactions[col].unique()) <= {0, 1}

    def test_values_are_valid(self, transactions):
        assert transactions["txn_id"].is_unique
        assert transactions[EXPECTED_COLUMNS].notna().all().all()
        assert (transactions["amount"] > 0).all()
        span = transactions["timestamp"].max() - transactions["timestamp"].min()
        assert span <= pd.Timedelta(days=generate_data.N_DAYS)

    def test_anomaly_rate_and_types(self, transactions):
        rate = transactions["ground_truth_anomaly"].mean()
        assert 0.02 <= rate <= 0.03
        injected = set(transactions.loc[transactions["ground_truth_anomaly"] == 1, "anomaly_type"])
        assert injected == set(generate_data.ANOMALY_TYPES)

    def test_labels_are_consistent(self, transactions):
        normal = transactions["ground_truth_anomaly"] == 0
        assert (transactions.loc[normal, "anomaly_type"] == "none").all()
        assert (transactions.loc[~normal, "anomaly_type"] != "none").all()

    def test_is_foreign_matches_country_for_subtle_anomalies(self, transactions):
        fc = transactions[transactions["anomaly_type"] == "foreign_channel"]
        assert (fc["is_foreign"] == 1).all()
        assert fc["country"].isin(generate_data.OFFSHORE_COUNTRIES).all()

    def test_generation_is_deterministic(self):
        a = generate_data.generate_transactions(seed=42, n_txns=3_000, n_accounts=100)
        b = generate_data.generate_transactions(seed=42, n_txns=3_000, n_accounts=100)
        c = generate_data.generate_transactions(seed=7, n_txns=3_000, n_accounts=100)
        pd.testing.assert_frame_equal(a, b)
        assert not a["amount"].equals(c["amount"])


# --------------------------------------------------------------------------- #
# 2. SQL control rules - hand-crafted edge cases
# --------------------------------------------------------------------------- #
class TestSqlRulesUnit:
    def test_velocity_flags_every_member_of_a_burst(self):
        df = _txns([("A", f"2026-11-05 10:0{m}:00", 20.0) for m in (0, 2, 4, 8)]
                   + [("A", "2026-11-05 12:00:00", 20.0)])
        assert _flags(df, "rule_velocity_spike") == [1, 1, 1, 1, 0]

    def test_velocity_ignores_three_txns_or_slow_bursts(self):
        three = _txns([("A", f"2026-11-05 10:0{m}:00", 20.0) for m in (0, 2, 4)])
        slow = _txns([("A", f"2026-11-05 10:{m:02d}:00", 20.0) for m in (0, 4, 8, 12)])
        assert sum(_flags(three, "rule_velocity_spike")) == 0
        # 4 txns spread over 12 minutes: no 10-minute window holds 4.
        assert sum(_flags(slow, "rule_velocity_spike")) == 0

    def test_velocity_is_partitioned_by_account(self):
        df = _txns([("A", "2026-11-05 10:00:00", 20.0), ("B", "2026-11-05 10:01:00", 20.0),
                    ("A", "2026-11-05 10:02:00", 20.0), ("B", "2026-11-05 10:03:00", 20.0)])
        assert sum(_flags(df, "rule_velocity_spike")) == 0

    def test_amount_outlier_requires_breach_and_baseline(self):
        history = [("A", f"2026-11-0{d} 12:00:00", 100.0) for d in range(1, 6)]
        breach = _txns(history + [("A", "2026-11-08 12:00:00", 450.0)])
        no_breach = _txns(history + [("A", "2026-11-08 12:00:00", 290.0)])
        thin = _txns(history[:3] + [("A", "2026-11-08 12:00:00", 900.0)])
        assert _flags(breach, "rule_amount_outlier")[-1] == 1
        assert _flags(no_breach, "rule_amount_outlier")[-1] == 0
        assert _flags(thin, "rule_amount_outlier")[-1] == 0  # < 5 prior txns -> no baseline

    def test_structuring_three_near_threshold_within_24h(self):
        df = _txns([("A", "2026-11-10 09:00:00", 9_500.0), ("A", "2026-11-10 15:00:00", 9_100.0),
                    ("A", "2026-11-11 05:00:00", 9_900.0), ("A", "2026-11-11 06:00:00", 120.0)])
        assert _flags(df, "rule_structuring") == [1, 1, 1, 0]

    def test_structuring_negative_cases(self):
        two = _txns([("A", "2026-11-10 09:00:00", 9_500.0), ("A", "2026-11-10 15:00:00", 9_100.0)])
        spread = _txns([("A", "2026-11-10 09:00:00", 9_500.0), ("A", "2026-11-11 08:00:00", 9_100.0),
                        ("A", "2026-11-12 07:00:00", 9_900.0)])
        over = _txns([("A", "2026-11-10 09:00:00", 10_000.0), ("A", "2026-11-10 10:00:00", 9_500.0),
                      ("A", "2026-11-10 11:00:00", 8_999.0)])
        for df in (two, spread, over):
            assert sum(_flags(df, "rule_structuring")) == 0

    def test_structuring_threshold_is_configurable(self):
        two = _txns([("A", "2026-11-10 09:00:00", 9_500.0), ("A", "2026-11-10 15:00:00", 9_100.0)])
        out = rules.apply_rules(two, rules.RuleConfig(structuring_min_txns=2))
        assert out["rule_structuring"].sum() == 2


# --------------------------------------------------------------------------- #
# 3. SQL control rules - full dataset
# --------------------------------------------------------------------------- #
class TestSqlRulesOnInjectedAnomalies:
    def _recall(self, ruled, anomaly_type, col="rule_flag"):
        return ruled.loc[ruled["anomaly_type"] == anomaly_type, col].mean()

    def test_velocity_rule_catches_injected_spikes(self, ruled):
        assert self._recall(ruled, "velocity_spike", "rule_velocity_spike") >= 0.98

    def test_structuring_rule_catches_injected_structuring(self, ruled):
        assert self._recall(ruled, "structuring", "rule_structuring") == 1.0
        flagged = ruled[ruled["rule_structuring"] == 1]
        assert flagged["amount"].between(9_000, 9_999.99).all()

    def test_amount_rule_catches_injected_outliers(self, ruled):
        assert self._recall(ruled, "amount_outlier", "rule_amount_outlier") >= 0.90

    def test_subtle_anomalies_evade_static_rules(self, ruled):
        # The design intent: static controls miss the subtle family, ML must add lift.
        assert self._recall(ruled, "foreign_channel") <= 0.10

    def test_rule_flag_and_count_are_consistent(self, ruled):
        total = ruled[rules.RULE_COLUMNS].sum(axis=1)
        assert (ruled["rule_count"] == total).all()
        assert ruled["rule_count"].between(0, 3).all()
        assert (ruled["rule_flag"] == (total > 0).astype(int)).all()
        assert (ruled.loc[ruled["rule_flag"] == 1, "rules_triggered"] != "").all()

    def test_rules_have_meaningful_precision(self, ruled):
        precision = ruled.loc[ruled["rule_flag"] == 1, "ground_truth_anomaly"].mean()
        assert precision >= 0.6


# --------------------------------------------------------------------------- #
# 4. ML scoring & triage
# --------------------------------------------------------------------------- #
class TestTriageScoring:
    def test_scores_bounded_0_to_100(self, scored):
        for col in ["ml_anomaly_score", "rule_severity", "triage_score"]:
            assert scored[col].between(0, 100).all(), col
            assert scored[col].notna().all(), col

    def test_risk_tiers_are_valid(self, scored):
        assert set(scored["risk_tier"].unique()) <= set(model.RISK_TIERS)
        assert set(scored["risk_tier"].unique()) == set(model.RISK_TIERS)

    def test_tiers_match_thresholds(self, scored):
        cfg = model.TriageConfig()
        expected = model.assign_tier(scored["triage_score"], cfg)
        assert (scored["risk_tier"].to_numpy() == expected).all()
        crit = scored.loc[scored["risk_tier"] == "Critical", "triage_score"]
        low = scored.loc[scored["risk_tier"] == "Low", "triage_score"]
        assert crit.min() >= cfg.critical_threshold > low.max()

    def test_tiers_are_ordered_by_risk(self, scored):
        rates = scored.groupby("risk_tier")["ground_truth_anomaly"].mean()
        assert rates["Critical"] > rates["Medium"] > rates["Low"]
        assert rates["High"] > rates["Medium"]

    def test_isolation_forest_flag_rate_matches_contamination(self, scored):
        assert scored["ml_flag"].mean() == pytest.approx(0.025, abs=0.002)

    def test_ml_catches_subtle_anomalies(self, scored):
        fc = scored[scored["anomaly_type"] == "foreign_channel"]
        assert fc["ml_flag"].mean() >= 0.8
        assert fc["priority_flag"].mean() >= 0.8

    def test_normalize_scores(self):
        out = model.normalize_scores(np.array([-3.0, 0.0, 5.0]))
        assert out.min() == 0 and out.max() == 100
        assert (model.normalize_scores(np.array([2.0, 2.0])) == 0).all()

    def test_audit_reason_for_every_exception(self, scored):
        exc = scored[scored["is_exception"] == 1]
        assert len(exc) > 0
        assert exc["audit_reason"].str.len().gt(20).all()
        assert (scored.loc[scored["is_exception"] == 0, "audit_reason"] == "").all()
        struct = scored[(scored["rule_structuring"] == 1)]
        assert struct["audit_reason"].str.contains("Structuring control").all()
        ml_only = exc[exc["rule_flag"] == 0]
        assert ml_only["audit_reason"].str.contains("No static control fired").all()


# --------------------------------------------------------------------------- #
# 5. Outputs & benchmark
# --------------------------------------------------------------------------- #
class TestOutputs:
    def test_artifacts_written_and_non_empty(self, pipeline_run):
        out = pipeline_run["dir"]
        for name in ["transactions.parquet", "transactions_ruled.parquet",
                     "scored_transactions.parquet", "metrics.json"]:
            path = out / name
            assert path.exists() and path.stat().st_size > 0, name
        on_disk = pd.read_parquet(out / "scored_transactions.parquet")
        assert len(on_disk) == 50_000
        assert {"triage_score", "risk_tier", "audit_reason"} <= set(on_disk.columns)

    def test_metrics_json_structure(self, pipeline_run):
        m = json.loads((pipeline_run["dir"] / "metrics.json").read_text())
        assert [r["approach"] for r in m["comparison"]] == [
            "Static SQL Rules", "Isolation Forest", "Combined Triage"]
        for row in m["comparison"]:
            assert 0 <= row["precision"] <= 1 and 0 <= row["recall"] <= 1
            assert row["flagged"] > 0
        assert {"static_rules_queue", "triage_priority_queue", "queue_reduction_pct",
                "analyst_hours_saved"} <= set(m["queue"])

    def test_combined_triage_beats_static_rules(self, metrics):
        comp = {r["approach"]: r for r in metrics["comparison"]}
        rules_m, combined = comp["Static SQL Rules"], comp["Combined Triage"]
        assert combined["precision"] > rules_m["precision"]
        assert combined["f1"] > rules_m["f1"]
        assert combined["recall"] >= rules_m["recall"]
        assert metrics["queue"]["queue_reduction_pct"] > 0
        assert metrics["queue"]["analyst_hours_saved"] > 0

    def test_hours_saved_formula(self, metrics):
        q = metrics["queue"]
        expected = (q["static_rules_queue"] - q["triage_priority_queue"]) * q["minutes_per_case"] / 60
        assert q["analyst_hours_saved"] == pytest.approx(expected, abs=0.01)


# --------------------------------------------------------------------------- #
# 6. Hardening regressions (bugs fixed in the pipeline audit)
# --------------------------------------------------------------------------- #
class TestHardeningRegressions:
    def test_subsecond_timestamps_use_exact_window_edges(self):
        # Span of 599.9s is "within 10 minutes"; 600.2s is not. A rounding epoch
        # cast (CAST(epoch(ts) AS BIGINT)) gets one of these wrong.
        inside = _txns([("A", "2026-11-05 10:00:00.0", 5), ("A", "2026-11-05 10:03:00", 5),
                        ("A", "2026-11-05 10:06:00", 5), ("A", "2026-11-05 10:09:59.9", 5)])
        outside = _txns([("A", "2026-11-05 10:00:00.4", 5), ("A", "2026-11-05 10:03:00", 5),
                         ("A", "2026-11-05 10:06:00", 5), ("A", "2026-11-05 10:10:00.6", 5)])
        assert _flags(inside, "rule_velocity_spike") == [1, 1, 1, 1]
        assert _flags(outside, "rule_velocity_spike") == [0, 0, 0, 0]

    def test_structuring_band_is_half_open(self):
        df = _txns([("A", "2026-11-05 10:00", 9_999.995), ("A", "2026-11-05 11:00", 9_000.0),
                    ("A", "2026-11-05 12:00", 9_500.0), ("A", "2026-11-05 13:00", 10_000.0)])
        assert _flags(df, "rule_structuring") == [1, 1, 1, 0]

    def test_duplicate_txn_ids_do_not_fan_out_joins(self):
        df = _txns([("A", f"2026-11-05 10:0{m}:00", 20.0) for m in range(4)])
        df["txn_id"] = "DUP"
        out = rules.apply_rules(df)
        assert len(out) == 4 and out["txn_id"].is_unique

    def test_string_and_timezone_timestamps_are_accepted(self):
        df = _txns([("A", f"2026-11-05 10:0{m}:00", 20.0) for m in range(4)])
        as_text = df.assign(timestamp=df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S"))
        as_tz = df.assign(timestamp=df["timestamp"].dt.tz_localize("UTC"))
        assert rules.apply_rules(as_text)["rule_velocity_spike"].sum() == 4
        assert rules.apply_rules(as_tz)["rule_velocity_spike"].sum() == 4

    def test_zero_baseline_does_not_crash_rationale(self):
        df = _txns([("A", f"2026-11-0{d} 12:00", 0.0) for d in range(1, 7)]
                   + [("A", "2026-11-08 12:00", 50.0)])
        scored, _ = model.score_transactions(rules.apply_rules(df))
        last = scored.iloc[-1]
        assert last["rule_amount_outlier"] == 1
        assert last["rule_severity"] == 90  # +Inf ratio caps at max amount severity
        assert "$0.00 30-day account average" in last["audit_reason"]

    def test_normalize_scores_is_nan_safe(self):
        out = model.normalize_scores(np.array([1.0, np.nan, np.inf, 3.0, -np.inf]))
        assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 100
        assert out[0] == 0 and out[3] == 100

    def test_ml_flag_rethreshold_matches_fitted_model(self, scored):
        flags = model.ml_flag_from_raw(scored["ml_raw_score"].to_numpy(), 0.025)
        assert (flags == scored["ml_flag"].to_numpy()).all()

    def test_unlabelled_data_scores_without_metrics_errors(self):
        df = _txns([("A", f"2026-11-0{d} 12:00", 100.0 + d) for d in range(1, 9)]
                   + [("B", f"2026-11-0{d} 13:00", 40.0) for d in range(1, 9)])
        df = df.drop(columns=["ground_truth_anomaly", "anomaly_type"])
        scored, m = model.score_transactions(rules.apply_rules(df))
        assert m["has_labels"] is False
        assert all(r["precision"] is None for r in m["comparison"])
        assert scored["triage_score"].between(0, 100).all()

    @pytest.mark.parametrize("kwargs", [dict(n_txns=2_000, n_accounts=50, n_days=5),
                                        dict(n_txns=200, n_accounts=50),
                                        dict(n_txns=50_000, n_accounts=100)])
    def test_generator_handles_small_configurations(self, kwargs):
        df = generate_data.generate_transactions(**kwargs)
        assert len(df) == kwargs["n_txns"]
        assert df["account_id"].nunique() <= kwargs["n_accounts"]

    def test_generator_rejects_invalid_sizes(self):
        with pytest.raises(ValueError):
            generate_data.generate_transactions(n_txns=10, n_accounts=50)
        with pytest.raises(ValueError):
            generate_data.generate_transactions(n_days=0)

    def test_config_validation(self):
        with pytest.raises(ValueError):
            rules.RuleConfig(structuring_low=10_000, structuring_high=9_000)
        with pytest.raises(ValueError):
            model.TriageConfig(contamination=0.9)
        with pytest.raises(ValueError):
            model.TriageConfig(high_threshold=90, critical_threshold=80)


class TestDeterminismAndIdempotency:
    def test_rerun_produces_identical_outputs(self, pipeline_run, tmp_path):
        from src import pipeline
        scored2, metrics2 = pipeline.run(verbose=False, data_dir=tmp_path)
        pd.testing.assert_frame_equal(pipeline_run["scored"], scored2)
        m1 = {k: v for k, v in pipeline_run["metrics"].items() if k != "generated_at"}
        m2 = {k: v for k, v in metrics2.items() if k != "generated_at"}
        assert m1 == m2
        assert not list(tmp_path.glob("*.tmp"))  # atomic writes leave no temp files

    def test_skip_generate_reuses_existing_file(self, pipeline_run, tmp_path):
        from src import pipeline
        src_txns = pd.read_parquet(pipeline_run["dir"] / "transactions.parquet")
        sample = src_txns[src_txns["account_id"].isin(src_txns["account_id"].unique()[:40])]
        sample.to_parquet(tmp_path / "transactions.parquet", index=False)
        scored, _ = pipeline.run(skip_generate=True, verbose=False, data_dir=tmp_path)
        assert len(scored) == len(sample)

    def test_metrics_json_is_strict_json(self, pipeline_run):
        text = (pipeline_run["dir"] / "metrics.json").read_text()
        assert "NaN" not in text and "Infinity" not in text
        assert model.load_metrics(pipeline_run["dir"] / "metrics.json")["comparison"]

    def test_load_metrics_reports_missing_and_corrupt(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            model.load_metrics(tmp_path / "nope.json")
        bad = tmp_path / "bad.json"
        bad.write_text("{corrupt")
        with pytest.raises(ValueError, match="corrupt"):
            model.load_metrics(bad)


class TestScoredInvariants:
    def test_no_nulls_in_core_outputs(self, scored):
        core = ["txn_id", "account_id", "timestamp", "amount", "rule_flag", "rule_count",
                "ml_anomaly_score", "ml_flag", "rule_severity", "triage_score", "risk_tier",
                "priority_flag", "is_exception", "audit_reason"]
        assert scored[core].notna().all().all()

    def test_flag_columns_are_binary(self, scored):
        for col in ["rule_flag", "ml_flag", "priority_flag", "is_exception", *rules.RULE_COLUMNS]:
            assert set(scored[col].unique()) <= {0, 1}, col

    def test_priority_flag_matches_tiers(self, scored):
        expected = scored["risk_tier"].isin(model.PRIORITY_TIERS).astype(int)
        assert (scored["priority_flag"] == expected).all()

    def test_features_are_finite(self, scored):
        assert np.isfinite(scored[model.FEATURES].to_numpy(dtype=float)).all()
