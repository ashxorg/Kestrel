"""PaySim medallion pipeline: ingest, contracts, features, time split, models, scoring, evaluation."""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from src import evaluation as E
from src import quality, registry
from src.packs import MOBILE_MONEY, get_pack, pack_for_metrics
from src.paysim import ingest
from src.paysim.models import ModelBundle
from src.paysim.pipeline import APPROACHES, reevaluate, run
from src.paysim.sample import make_sample
from src.paysim.simulate import MobileScenario, simulate_mobile
from src.paysim.transform import FULL_FEATURES, MobileRuleConfig
from src.query_engine import run_query


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("paysim")
    src = root / "sample.csv"
    make_sample(30_000, seed=7).to_csv(src, index=False)
    out = root / "data" / "paysim"
    manifest = run(src, out, verbose=False)
    return {"root": root, "src": src, "out": out, "manifest": manifest,
            "metrics": json.loads((out / "metrics.json").read_text(encoding="utf-8"))}


def _q(path, sql):
    with duckdb.connect() as con:
        return con.execute(sql.replace("FROM T", f"FROM read_parquet('{path.as_posix()}')", 1)).df()


class TestIngest:
    def test_shape_detection(self, built):
        cols = ingest.detect_columns(built["src"])
        assert ingest.is_paysim_shaped(cols)
        assert not ingest.is_paysim_shaped(["txn_id", "amount", "timestamp"])

    def test_missing_column_rejected(self, tmp_path):
        bad = tmp_path / "bad.csv"
        make_sample(2_000).drop(columns=["nameDest"]).to_csv(bad, index=False)
        with pytest.raises(ingest.IngestError):
            ingest.write_bronze(bad, tmp_path / "bronze.parquet")

    def test_fingerprint_is_content_hash(self, built, tmp_path):
        copy = tmp_path / "copy.csv"
        copy.write_bytes(built["src"].read_bytes())
        assert ingest.fingerprint(copy)["sha256"] == ingest.fingerprint(built["src"])["sha256"]

    def test_bronze_has_unique_lineage_ids(self, built):
        df = _q(built["out"] / "bronze" / "transactions.parquet", "SELECT COUNT(*) n, COUNT(DISTINCT row_id) u FROM T")
        assert df["n"][0] == df["u"][0] == 30_000


class TestContract:
    def test_contract_passes_on_clean_data(self, built):
        report = json.loads((built["out"] / "quality.json").read_text(encoding="utf-8"))
        assert report["passed"] and report["rows"] == 30_000
        assert {c["status"] for c in report["checks"]} <= {"pass", "warn", "info"}

    def test_contract_blocks_bad_data(self):
        df = make_sample(2_000)
        df.loc[0, "amount"] = -5.0
        df.loc[1, "type"] = "BITCOIN"
        df["row_id"] = np.arange(len(df))
        with duckdb.connect() as con:
            con.register("raw", df)
            rel = "(SELECT *, COUNT(*) OVER (PARTITION BY row_id) AS rid_dupes FROM raw)"
            with pytest.raises(quality.ContractViolation) as exc:
                quality.run_contract(con, rel, "paysim_raw", quality.PAYSIM_RAW)
            report = quality.run_contract(con, rel, "paysim_raw", quality.PAYSIM_RAW, raise_on_error=False)
        assert "amount" in str(exc.value) or "type" in str(exc.value)
        failed = {c["name"] for c in report["checks"] if c["status"] == "fail"}
        assert failed and not report["passed"]


class TestSilver:
    def test_time_split_boundaries(self, built):
        df = _q(built["out"] / "silver" / "transactions.parquet",
                "SELECT split, MIN(step) lo, MAX(step) hi FROM T GROUP BY split")
        b = {r.split: (r.lo, r.hi) for r in df.itertuples()}
        assert b["train"][1] <= 300 < b["valid"][0] and b["valid"][1] <= 360 < b["test"][0]

    def test_recipient_window_uses_no_future_rows(self, built):
        """dest_fanin_24h must equal a brute-force count over the trailing 24 steps (inclusive)."""
        silver = pd.read_parquet(built["out"] / "silver" / "transactions.parquet",
                                 columns=["counterparty_id", "step", "is_outflow", "dest_fanin_24h"])
        busiest = silver["counterparty_id"].value_counts().index[0]
        g = silver[silver["counterparty_id"] == busiest]
        for _, r in g.head(30).iterrows():
            window = g[(g["step"] > r["step"] - 24) & (g["step"] <= r["step"])]
            assert r["dest_fanin_24h"] == window["is_outflow"].sum()

    def test_controls_match_their_definitions(self, built):
        df = pd.read_parquet(built["out"] / "silver" / "transactions.parquet")
        cfg = MobileRuleConfig()
        expect_large = (df["merchant_category"] == "TRANSFER") & (df["amount"] > cfg.large_transfer_threshold)
        assert (df["rule_large_transfer"] == expect_large.astype(int)).all()
        assert (df["rule_flag"] == (df["rule_count"] > 0).astype(int)).all()
        assert df[FULL_FEATURES].notna().all().all()


class TestModelsAndScoring:
    def test_manifest_lineage(self, built):
        m = built["manifest"]
        stages = [s["stage"] for s in m["stages"]]
        assert stages == ["fingerprint", "bronze", "contract", "silver", "train", "score", "gold", "evaluate"]
        assert m["rows"]["bronze"] == 30_000 and len(m["source"]["sha256"]) == 64
        for rel in m["outputs"].values():
            assert (built["out"] / rel).exists()

    def test_rerun_is_cached(self, built):
        again = run(built["src"], built["out"], verbose=False)
        assert again.get("cached") is True

    def test_bundle_round_trip(self, built):
        b = ModelBundle.load(built["out"] / "models")
        silver = pd.read_parquet(built["out"] / "silver" / "transactions.parquet").head(500)
        p = b.fraud_probability(silver)
        assert p.shape == (500,) and ((p >= 0) & (p <= 1)).all()
        assert "behaviour_threshold" in b.meta

    def test_scored_columns_and_tiers(self, built):
        df = pd.read_parquet(built["out"] / "gold" / "scored.parquet")
        assert len(df) == 30_000
        assert set(df["risk_tier"]) <= {"Critical", "High", "Medium", "Low"}
        assert df["triage_score"].between(0, 100).all()
        exc = df[df["is_exception"] == 1]
        assert (exc["audit_reason"].str.len() > 0).all()
        assert (df.loc[df["is_exception"] == 0, "audit_reason"] == "").all()

    def test_app_frame_keeps_every_fraud_and_priority_case(self, built):
        scored = pd.read_parquet(built["out"] / "gold" / "scored.parquet",
                                 columns=["txn_id", "ground_truth_anomaly", "priority_flag"])
        app = pd.read_parquet(built["out"] / "gold" / "app_frame.parquet", columns=["txn_id"])
        must = set(scored.loc[(scored["ground_truth_anomaly"] == 1) | (scored["priority_flag"] == 1), "txn_id"])
        assert must <= set(app["txn_id"]) and app["txn_id"].is_unique


class TestEvaluation:
    def test_comparison_shape_and_intervals(self, built):
        comp = built["metrics"]["comparison"]
        assert [r["approach"] for r in comp] == [a for a, _ in APPROACHES]
        for r in comp:
            lo, hi = r["recall_ci"]
            assert lo <= r["recall"] <= hi
            assert 0 <= r["value_recall"] <= 1

    def test_evaluation_is_out_of_time(self, built):
        ev = built["metrics"]["evaluation"]
        assert ev["split"]["test"]["steps"][0] > 360
        tested = sum(r["true_positives"] + (r["flagged"] - r["true_positives"]) for r in built["metrics"]["comparison"]
                     if r["approach"] == "Static SQL Rules")
        assert tested <= ev["split"]["test"]["rows"]
        assert {"curves", "calibration", "capacity", "importance", "ablation"} <= set(ev)

    def test_metrics_schema_compatible_with_console(self, built):
        m = built["metrics"]
        assert pack_for_metrics(m) is MOBILE_MONEY
        assert {"dataset", "comparison", "queue", "risk_tiers", "config"} <= set(m)
        assert (built["out"] / "models" / "MODEL_CARD.md").exists()

    def test_reevaluate(self, built):
        m = reevaluate(built["out"], log=lambda _m: None)
        assert m["comparison"] == built["metrics"]["comparison"]

    def test_score_mode_without_labels(self, built, tmp_path):
        unlabelled = tmp_path / "new.csv"
        make_sample(8_000, seed=99).drop(columns=["isFraud", "isFlaggedFraud"]).to_csv(unlabelled, index=False)
        out = tmp_path / "uploads" / "new"
        run(unlabelled, out, mode="score", models_dir=built["out"] / "models", verbose=False)
        m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert m["has_labels"] is False
        assert all(r["precision"] is None for r in m["comparison"])
        assert m["dataset"]["transactions"] == 8_000

    def test_training_requires_labels(self, tmp_path):
        unlabelled = tmp_path / "x.csv"
        make_sample(3_000).drop(columns=["isFraud"]).to_csv(unlabelled, index=False)
        with pytest.raises(ValueError, match="label"):
            run(unlabelled, tmp_path / "out", verbose=False)


class TestEvaluationHelpers:
    def test_prf_ci_brackets_point(self):
        rng = np.random.default_rng(0)
        y = rng.random(5_000) < 0.05
        pred = y ^ (rng.random(5_000) < 0.03)
        r = E.prf_with_ci(y, pred)
        assert r["precision_ci"][0] <= r["precision"] <= r["precision_ci"][1]

    def test_best_threshold_and_capacity(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        s = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
        assert E.best_f1_threshold(y, s) == pytest.approx(0.7)
        cap = E.capacity_curve(y, s, np.ones(6), capacities=[3, 6])
        assert cap[0]["recall"] == 1.0 and cap[0]["precision"] == 1.0

    def test_calibration_bins(self):
        rng = np.random.default_rng(1)
        p = rng.random(10_000)
        y = rng.random(10_000) < p
        cal = E.calibration(y, p)
        assert cal["brier"] < 0.2 and len(cal["bins"]) >= 5


class TestPackIntegration:
    def test_query_engine_on_gold_parquet(self, built):
        path = built["out"] / "gold" / "scored.parquet"
        res = run_query(path, "top 5 recipients by account drains", MOBILE_MONEY)
        assert res.kind == "top_accounts" and "counterparty_id" in res.frame.columns
        res = run_query(path, "critical transfers above $100k", MOBILE_MONEY, max_rows=50)
        assert len(res.frame) <= 50 and res.total_matches >= len(res.frame)
        assert (res.frame["merchant_category"] == "TRANSFER").all()
        res = run_query(path, "compare rules vs ML recall", MOBILE_MONEY)
        assert "Gradient Boosting" in set(res.frame["approach"])

    def test_simulator_baseline_and_levers(self, built):
        whatif = pd.read_parquet(built["out"] / "gold" / "whatif.parquet")
        gb_t = built["metrics"]["config"]["gb_threshold"]
        base = simulate_mobile(whatif, MobileScenario(), gb_t)
        assert base.row()["Priority queue"] == int((whatif["risk_tier"].isin(["Critical", "High"])).sum())
        strict = simulate_mobile(whatif, MobileScenario(name="strict", large_transfer_threshold=1_000_000), gb_t)
        assert strict.metrics["queue"]["static_rules_queue"] <= base.metrics["queue"]["static_rules_queue"]
        with pytest.raises(ValueError):
            MobileScenario(high_threshold=99, critical_threshold=50).validate()

    def test_registry_discovers_runs(self, built):
        found = registry.discover(built["root"] / "data")
        ids = {d.id: d for d in found}
        assert "paysim" in ids and ids["paysim"].is_large and ids["paysim"].pack is get_pack("mobile_money")
        assert registry.new_upload_id("My File (v2).csv", built["root"] / "data") == "my-file-v2"


def test_find_source_accepts_the_kaggle_file_name(tmp_path):
    from src.paysim.pipeline import find_source

    kaggle = tmp_path / "PS_20174392719_1491204439457_log.csv"
    make_sample(50, seed=1).to_csv(kaggle, index=False)
    (tmp_path / "notes.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    assert find_source(tmp_path) == kaggle
