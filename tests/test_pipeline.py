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

from src import generate_data, model, pipeline, rules

EXPECTED_COLUMNS = [
    "txn_id", "account_id", "timestamp", "amount", "merchant_category", "country",
    "channel", "is_foreign", "ground_truth_anomaly", "anomaly_type",
]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """Run the full pipeline once, writing every artefact into a temp directory."""
    out = tmp_path_factory.mktemp("data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline, "TRANSACTIONS", out / "transactions.parquet")
        mp.setattr(pipeline, "RULED", out / "transactions_ruled.parquet")
        mp.setattr(model, "SCORED_OUT", out / "scored_transactions.parquet")
        mp.setattr(model, "METRICS_OUT", out / "metrics.json")
        scored, metrics = pipeline.run(skip_generate=False, verbose=False)
    return {"dir": out, "scored": scored, "metrics": metrics}


@pytest.fixture(scope="session")
def transactions(pipeline_run):
    return pd.read_parquet(pipeline_run["dir"] / "transactions.parquet")


@pytest.fixture(scope="session")
def ruled(pipeline_run):
    return pd.read_parquet(pipeline_run["dir"] / "transactions_ruled.parquet")


@pytest.fixture(scope="session")
def scored(pipeline_run):
    return pipeline_run["scored"]


@pytest.fixture(scope="session")
def metrics(pipeline_run):
    return pipeline_run["metrics"]


def _txns(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Build a minimal transaction frame from (account_id, timestamp, amount) tuples."""
    df = pd.DataFrame(rows, columns=["account_id", "timestamp", "amount"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.insert(0, "txn_id", [f"T{i:04d}" for i in range(len(df))])
    df["merchant_category"] = "Retail"
    df["country"] = "CA"
    df["channel"] = "POS"
    df["is_foreign"] = 0
    df["ground_truth_anomaly"] = 0
    df["anomaly_type"] = "none"
    return df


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
