"""Console smoke tests: every page renders against every kind of dataset, headless.

Builds a temp data directory holding the retail demo run (shared session fixture), a
PaySim-shaped sample through the medallion pipeline and a generic upload with
non-standard headers, then renders each page with Streamlit's AppTest.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import llm, model, registry, schema
from src.paysim.pipeline import run as paysim_run
from src.paysim.sample import make_sample
from src.pipeline import quality_report, score_dataframe
from ui import lab_charts, theme

PAGES = ["overview", "investigate", "queue", "entity", "lab", "whatif", "pipeline", "copilot", "byod"]


@pytest.fixture(scope="module")
def console_data(pipeline_run, scored):
    root = pipeline_run["dir"]
    src = root / "paysim_sample.csv"
    make_sample(20_000, seed=3).to_csv(src, index=False)
    paysim_run(src, root / "paysim", verbose=False)

    raw = scored[[*schema.CANONICAL_COLUMNS, "ground_truth_anomaly"]].head(3_000).rename(
        columns={"account_id": "Customer No", "amount": "Txn Amount", "timestamp": "Posted At",
                 "ground_truth_anomaly": "Is Fraud"})
    result = score_dataframe(raw, mapping=schema.suggest_column_mapping(list(raw.columns)), auto_map=False)
    up = root / "uploads" / "generic-test"
    metrics = {**result.metrics, "pack": "retail"}
    metrics.setdefault("dataset", {})["name"] = "Generic upload"
    base = [c for c in [*schema.CANONICAL_COLUMNS, *schema.LABEL_COLUMNS] if c in result.scored]
    quality_report(result.scored[base], up / "quality.json")
    model.save_outputs(result.scored, metrics, up / "scored_transactions.parquet", up / "metrics.json")
    return root


def _render_page():
    import streamlit as st

    from ui import context, theme
    from ui.views import byod, copilot, entity, investigate, model_lab, overview, pipeline, queue, whatif

    views = dict(overview=overview, investigate=investigate, queue=queue, entity=entity, lab=model_lab,
                 whatif=whatif, pipeline=pipeline, copilot=copilot, byod=byod)
    pal = theme.palette("dark")
    ctx = context.build("dark", pal, list(views))
    st.session_state["_pages"] = {}
    views[st.session_state["_page"]].render(ctx)


def test_registry_finds_all_three_kinds(console_data, monkeypatch):
    monkeypatch.setattr(registry, "DATA", console_data)
    kinds = {d.kind: d for d in registry.discover()}
    assert set(kinds) == {"demo", "paysim", "upload"}
    assert kinds["paysim"].is_large and kinds["paysim"].pack.key == "mobile_money"
    assert kinds["upload"].has_labels


@pytest.mark.parametrize("dataset", ["demo", "paysim", "generic-test"])
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(console_data, monkeypatch, dataset, page):
    monkeypatch.setattr(registry, "DATA", console_data)
    monkeypatch.setenv("OLLAMA_DISABLED", "1")
    at = AppTest.from_function(_render_page, default_timeout=120)
    at.session_state["dataset_id"] = dataset
    at.session_state["_page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    heroes = [m.value for m in at.markdown if "hero-title" in m.value]
    assert heroes, "page hero missing - the page did not render"


@pytest.fixture(scope="module")
def paysim(console_data):
    out = console_data / "paysim"
    return {name: json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("metrics", "manifest", "quality")}


class TestLabCharts:
    @pytest.mark.parametrize("mode", ["dark", "light"])
    def test_evaluation_charts_build(self, paysim, mode):
        p = theme.palette(mode)
        ev = paysim["metrics"]["evaluation"]
        figs = [lab_charts.pr_curves(ev["curves"], p), lab_charts.ci_forest(paysim["metrics"]["comparison"], p),
                lab_charts.capacity_chart(ev["capacity"], p), lab_charts.capacity_chart(ev["capacity"], p, value=True),
                lab_charts.stage_timings(paysim["manifest"]["stages"], p)]
        assert all(len(f.data) for f in figs)

    def test_lineage_is_valid_dot_without_rgba(self, paysim):
        p = theme.palette("dark")
        for manifest in (paysim["manifest"], None):
            dot = lab_charts.lineage_dot(manifest, paysim["quality"], paysim["metrics"], p)
            assert dot.startswith("digraph G {") and dot.rstrip().endswith("}")
            assert "rgba" not in dot  # Graphviz cannot parse rgba() colours

    def test_long_source_names_are_shortened(self, paysim):
        manifest = {**paysim["manifest"], "source": {"file": "x" * 200}}
        dot = lab_charts.lineage_dot(manifest, paysim["quality"], paysim["metrics"], theme.palette("dark"))
        assert "x" * 30 not in dot


class TestUploadHelpers:
    def test_bank_export_headers_auto_map(self):
        m = schema.suggest_column_mapping(["Customer No", "Posting Date", "Trans Amount", "Is Fraud"])
        assert m["account_id"] == "Customer No"
        assert m["timestamp"] == "Posting Date"
        assert m["amount"] == "Trans Amount"
        assert m["ground_truth_anomaly"] == "Is Fraud"

    def test_quality_report_creates_its_folder(self, transactions, tmp_path):
        out = tmp_path / "new" / "nested" / "quality.json"
        quality_report(transactions, out, verbose=False)
        assert json.loads(out.read_text(encoding="utf-8"))["summary"]["fail"] == 0


class TestBriefingCaveats:
    def test_leakage_and_prior_shift_are_stated(self):
        metrics = {"evaluation": {"ablation": {"full_model": {"average_precision": 0.9999},
                                               "behaviour_only": {"average_precision": 0.51}},
                                  "prior_shift": 4.27}}
        caveats = llm.metric_caveats(metrics)
        assert any("0.5100" in c for c in caveats) and any("4.3x" in c for c in caveats)

    def test_unlabelled_data_says_so(self):
        assert any("no fraud labels" in c for c in llm.metric_caveats({"has_labels": False}))

    def test_fallback_briefing_includes_a_caveat(self, metrics):
        assert "Watch out:" in llm.fallback_briefing(metrics)

    def test_facts_carry_caveats(self, metrics):
        assert llm.metrics_facts(metrics)["caveats"]


def test_frame_types_survive_parquet_roundtrip(console_data):
    frame = pd.read_parquet(console_data / "paysim" / "gold" / "app_frame.parquet")
    assert {"txn_id", "triage_score", "risk_tier"} <= set(frame.columns)
