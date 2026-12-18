"""REST API: scoring contract, validation, investigations and explanations (local, no network)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src import api, llm, registry
from src.paysim import serve
from src.paysim.pipeline import run
from src.paysim.sample import make_sample


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    src = root / "sample.csv"
    make_sample(20_000, seed=3).to_csv(src, index=False)
    data = root / "data"
    run(src, data / "paysim", verbose=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(registry, "DATA", data)
    mp.setattr(serve, "DEFAULT_MODELS", data / "paysim" / "models")
    mp.setenv("OLLAMA_DISABLED", "1")
    llm._STATUS_CACHE.clear()
    yield TestClient(api.app)
    mp.undo()
    llm._STATUS_CACHE.clear()


DRAIN = {"step": 410, "type": "TRANSFER", "amount": 181000.0, "nameOrig": "C1305486145",
         "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "nameDest": "C553264065",
         "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
COFFEE = {"step": 12, "type": "PAYMENT", "amount": 4.5, "nameOrig": "C1000000001",
          "oldbalanceOrg": 2500.0, "newbalanceOrig": 2495.5, "nameDest": "M2000000001",
          "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["models_ready"] is True
    assert body["copilot"]["available"] is False and body["datasets"] >= 1


def test_datasets_and_metrics(client):
    ds = client.get("/datasets").json()
    assert any(d["id"] == "paysim" and d["pack"] == "mobile_money" for d in ds)
    m = client.get("/datasets/paysim/metrics").json()
    assert m["pack"] == "mobile_money" and m["comparison"]
    assert client.get("/datasets/paysim/quality").json()["passed"] is True
    assert client.get("/datasets/nope/metrics").status_code == 404


def test_score_ranks_a_drain_above_a_coffee(client):
    r = client.post("/score", json={"transactions": [DRAIN, COFFEE]})
    assert r.status_code == 200, r.text
    body = r.json()
    drain, coffee = body["results"]
    assert body["scored"] == 2 and drain["triage_score"] > coffee["triage_score"]
    assert "Account emptied" in drain["controls"] and drain["priority"]
    assert coffee["risk_tier"] == "Low" and coffee["audit_reason"] == ""
    assert 0 <= drain["fraud_probability"] <= 1


@pytest.mark.parametrize("bad", [
    {**DRAIN, "type": "BITCOIN"},
    {**DRAIN, "amount": -1},
    {**DRAIN, "step": 0},
    {**DRAIN, "extra_field": 1},
    {k: v for k, v in DRAIN.items() if k != "nameDest"},
])
def test_score_validation(client, bad):
    assert client.post("/score", json={"transactions": [bad]}).status_code == 422


def test_score_rejects_empty_batch(client):
    assert client.post("/score", json={"transactions": []}).status_code == 422


def test_query(client):
    r = client.post("/query", json={"prompt": "critical transfers above $100k", "max_rows": 25})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["engine"] == "rules" and "SELECT" in body["sql"] and len(body["rows"]) <= 25
    assert body["total_matches"] >= len(body["rows"])
    assert all(row["merchant_category"] == "TRANSFER" for row in body["rows"])


def test_query_injection_is_inert(client):
    r = client.post("/query", json={"prompt": "account C1'; DROP TABLE scored; --"})
    assert r.status_code == 200 and "DROP" not in r.json()["sql"]


def test_explain(client):
    row = client.post("/query", json={"prompt": "critical", "max_rows": 1}).json()["rows"][0]
    r = client.post("/explain", json={"txn_id": row["txn_id"]})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "rules" and row["txn_id"] in body["narrative"]
    assert client.post("/explain", json={"txn_id": "PS99999999"}).status_code == 404
    assert client.post("/explain", json={"txn_id": "x' OR 1=1"}).status_code == 422
