"""Shared fixtures: one full pipeline run per test session, isolated in a temp dir."""

from __future__ import annotations

import pandas as pd
import pytest

from src import pipeline


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """Run the full pipeline once, writing every artefact into a temp directory."""
    out = tmp_path_factory.mktemp("data")
    scored, metrics = pipeline.run(skip_generate=False, verbose=False, data_dir=out)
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
