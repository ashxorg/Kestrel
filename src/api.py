"""
REST API for the control-testing engine.

    uvicorn src.api:app --port 8000        # docs at http://localhost:8000/docs

Endpoints
    GET  /health                      liveness, model and copilot status
    GET  /datasets                    scored datasets the engine can serve
    GET  /datasets/{id}/metrics       evaluation metrics (metrics.json)
    GET  /datasets/{id}/quality       data-contract report
    POST /score                       score PaySim-shaped transactions with the saved models
    POST /query                       natural-language investigation -> audited SQL + rows
    POST /explain                     case narrative for one transaction (local model or template)

Everything runs locally: models are loaded from disk, the copilot talks only to a
local Ollama server, and no request leaves the machine.
"""

from __future__ import annotations

import json
import re
import time
from typing import Literal

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src import llm, registry
from src.paysim import serve
from src.paysim.models import MODEL_VERSION
from src.query_engine import describe_spec, run_query, understood

API_VERSION = "2.0.0"
SAFE_TXN = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")

app = FastAPI(title="Fraud Check API", version=API_VERSION,
              description="Send payments and get risk scores back, ask questions in plain English, and get case "
                          "write-ups. Runs entirely on this computer: no cloud services, no keys, no cost.")


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "step": 410, "type": "TRANSFER", "amount": 181000.0, "nameOrig": "C1305486145",
        "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "nameDest": "C553264065",
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0}})

    step: int = Field(ge=1, le=100_000, description="Hour index since the start of the ledger")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=1, max_length=32)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    nameDest: str = Field(min_length=1, max_length=32)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)
    isFraud: int | None = Field(default=None, ge=0, le=1)
    isFlaggedFraud: int | None = Field(default=None, ge=0, le=1)


class ScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=10_000)


class ScoredTransaction(BaseModel):
    txn_id: str
    risk_tier: str
    triage_score: float
    fraud_probability: float
    fraud_score: float
    behaviour_score: float
    anomaly_score: float
    controls: list[str]
    priority: bool
    audit_reason: str


class ScoreResponse(BaseModel):
    model_version: str
    scored: int
    priority_cases: int
    seconds: float
    results: list[ScoredTransaction]


class QueryRequest(BaseModel):
    dataset: str = "paysim"
    prompt: str = Field(min_length=1, max_length=llm.MAX_PROMPT_CHARS)
    use_llm: bool = False
    max_rows: int = Field(default=100, ge=1, le=5_000)


class ExplainRequest(BaseModel):
    dataset: str = "paysim"
    txn_id: str = Field(min_length=1, max_length=32)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _dataset(ds_id: str) -> registry.Dataset:
    try:
        return registry.get(ds_id)
    except KeyError:
        raise HTTPException(404, f"No data called {ds_id!r}. See GET /datasets for what is available.") from None


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict:
    st = llm.status()
    models_ready = (serve.DEFAULT_MODELS / "model_meta.json").exists()
    return {"status": "ok", "version": API_VERSION, "model_version": MODEL_VERSION if models_ready else None,
            "models_ready": models_ready, "datasets": len(registry.discover()),
            "copilot": {"available": st.available, "model": st.model, "detail": st.detail}}


@app.get("/datasets")
def datasets() -> list[dict]:
    return [d.to_dict() for d in registry.discover()]


@app.get("/datasets/{ds_id}/metrics")
def dataset_metrics(ds_id: str) -> dict:
    return _dataset(ds_id).metrics()


@app.get("/datasets/{ds_id}/quality")
def dataset_quality(ds_id: str) -> dict:
    path = _dataset(ds_id).optional("quality.json")
    if path is None:
        raise HTTPException(404, "This data has no quality check results.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    t0 = time.perf_counter()
    raw = pd.DataFrame([t.model_dump() for t in req.transactions])
    try:
        scored = serve.score_batch(raw)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    results = [ScoredTransaction(
        txn_id=r.txn_id, risk_tier=r.risk_tier, triage_score=round(float(r.triage_score), 2),
        fraud_probability=round(float(r.ml_fraud_prob), 6), fraud_score=round(float(r.ml_fraud_score), 2),
        behaviour_score=round(float(r.ml_behaviour_score), 2), anomaly_score=round(float(r.ml_anomaly_score), 2),
        controls=[c.strip() for c in re.split(r"[;,]", str(r.rules_triggered or "")) if c.strip()],
        priority=bool(r.priority_flag), audit_reason=r.audit_reason or "")
        for r in scored.itertuples()]
    return ScoreResponse(model_version=MODEL_VERSION, scored=len(results),
                         priority_cases=sum(r.priority for r in results),
                         seconds=round(time.perf_counter() - t0, 3), results=results)


@app.post("/query")
def query(req: QueryRequest) -> dict:
    ds = _dataset(req.dataset)
    interp = llm.interpret(req.prompt, use_llm=req.use_llm, pack=ds.pack)
    result = run_query(ds.scored_path, interp.spec, ds.pack, max_rows=req.max_rows)
    frame = result.frame.drop(columns=[c for c in result.frame.columns if c.startswith("_")], errors="ignore")
    return {"dataset": ds.id, "engine": interp.source, "engine_detail": interp.detail,
            "understood": understood(interp.spec) or interp.source == "llm",
            "filters": describe_spec(interp.spec, ds.pack), "spec": interp.spec.to_dict(), "sql": result.sql,
            "summary": result.summary, "total_matches": result.total_matches, "rows": _records(frame)}


@app.post("/explain")
def explain(req: ExplainRequest) -> dict:
    if not SAFE_TXN.match(req.txn_id):
        raise HTTPException(422, "That payment ID isn't valid.")
    ds = _dataset(req.dataset)
    path = ds.scored_path.as_posix().replace("'", "''")
    with duckdb.connect() as con:
        rows = con.execute(f"SELECT * FROM read_parquet('{path}') WHERE txn_id = ? LIMIT 1", [req.txn_id]).df()
    if rows.empty:
        raise HTTPException(404, f"Payment {req.txn_id} was not found in {ds.id}.")
    row = _records(rows)[0]
    text, source = llm.narrate_case(row, ds.pack)
    return {"txn_id": req.txn_id, "dataset": ds.id, "source": source, "narrative": text,
            "facts": llm.case_facts(row, ds.pack)}
