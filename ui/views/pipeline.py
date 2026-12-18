"""Data pipeline & quality: lineage, stage timings, data contract results, manifest and data dictionary."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from ui import components as C
from ui import lab_charts as L
from ui.context import Ctx, guarded

PLOT = {"displaylogo": False}

DICTIONARY = {
    "txn_id": "Stable transaction id (PaySim: derived from the source row number)",
    "row_id": "Lineage id: zero-based position of the row in the source file",
    "step": "PaySim hour index (1 = first hour of the ledger)",
    "timestamp": "Event time (PaySim: 2026-10-01 00:00 + step hours)",
    "account_id": "Paying customer / account",
    "counterparty_id": "Receiving customer (C...) or merchant (M...)",
    "merchant_category": "Transaction type (PaySim) or merchant category (retail)",
    "amount": "Transaction amount in USD",
    "oldbalanceOrg": "Payer balance before the transaction (PaySim source field)",
    "newbalanceOrig": "Payer balance after the transaction (PaySim source field)",
    "oldbalanceDest": "Recipient balance before the transaction (PaySim source field)",
    "newbalanceDest": "Recipient balance after the transaction (PaySim source field)",
    "log_amount": "ln(1 + amount)", "hour_of_day": "Hour of day (0-23)", "day": "Day of the ledger (1-31)",
    "is_transfer": "Type indicator", "is_cash_out": "Type indicator", "is_payment": "Type indicator",
    "is_cash_in": "Type indicator", "is_debit": "Type indicator", "is_outflow": "1 for TRANSFER or CASH_OUT",
    "dest_is_merchant": "Recipient is a merchant (M...)",
    "rule_account_drain": "Control: payer's entire balance moved in one transfer / cash-out",
    "rule_dest_not_credited": "Control: customer recipient's balance never moved",
    "rule_large_transfer": "Control: transfer above the large-transfer threshold",
    "rule_mule_fan_in": "Control: recipient got 3+ transfers / cash-outs in 24h",
    "ground_truth_anomaly": "Validation label (1 = fraud / injected anomaly); never a model input",
    "incumbent_flag": "PaySim's own isFlaggedFraud rule (> $200k transfer) - the incumbent benchmark",
    "split": "Time window: train / valid / test",
    "dest_fanin_24h": "Transfers / cash-outs into the same recipient in the trailing 24 hours (incl. current)",
    "dest_amount_24h": "Value received by the recipient in the trailing 24 hours",
    "dest_prior_txns": "Recipient's transactions strictly before this hour",
    "amount_to_balance": "Amount / payer's opening balance (capped at 100)",
    "orig_drained": "Payer's opening balance moved in full, leaving zero",
    "orig_balance_error": "Payer ledger break: opening - amount - closing",
    "dest_balance_error": "Recipient ledger break: opening + amount - closing",
    "dest_zero_both": "Customer recipient's balance is zero before and after receiving funds",
    "rule_count": "Number of SQL controls that fired",
    "rule_flag": "1 if any SQL control fired",
    "rules_triggered": "Names of the controls that fired",
    "rule_severity": "0-100 severity of the strongest control breach (+8 per extra control)",
    "ml_fraud_prob": "Gradient-boosting fraud probability (prior-corrected)",
    "ml_fraud_score": "Fraud probability x 100",
    "ml_behaviour_score": "Behaviour-only model score (no balance fields) x 100",
    "ml_raw_score": "Isolation Forest raw anomaly score (higher = more anomalous)",
    "ml_anomaly_score": "Isolation Forest score scaled 0-100",
    "ml_flag": "Isolation Forest alert (raw score above the training-window threshold)",
    "gb_flag": "Fraud-model alert (score above the validation-chosen threshold)",
    "triage_score": "Blended 0-100 priority: severity + model, or model alone when no control fired",
    "risk_tier": "Critical / High / Medium / Low from triage cut-offs",
    "priority_flag": "1 for Critical or High",
    "is_exception": "1 if any control or model flagged it, or the tier is above Low",
    "audit_reason": "Plain-English rationale with the recommended action",
    "anomaly_type": "Validation label detail (fraud_<type> or injected pattern)",
}


@st.cache_data(show_spinner=False, max_entries=8)
def _schema(path: str, mtime: float) -> pd.DataFrame:
    with duckdb.connect() as con:
        return con.execute("SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM read_parquet(?))",
                           [path]).df()


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:,.0f} {unit}"
        n /= 1024
    return f"{n:,.1f} TB"


@guarded("Data Pipeline")
def render(ctx: Ctx) -> None:
    P, m, q = ctx.P, ctx.manifest, ctx.quality
    st.markdown(C.page_hero("Data pipeline & quality",
                            "Where every number comes from: medallion lineage with live row counts, a data contract "
                            "enforced before modelling, stage timings, and the reproducibility manifest.",
                            kicker="Data engineering"), unsafe_allow_html=True)
    if m:
        total = m.get("seconds", 0)
        rows = m.get("rows", {}).get("bronze", 0)
        cards = [C.Kpi("Rows processed", f"{rows:,}", "bronze → silver → gold", accent=P.accent),
                 C.Kpi("End-to-end runtime", f"{total / 60:,.1f}", f"{rows / max(total, 1):,.0f} rows/s", unit="min",
                       accent=P.tiers["Medium"]),
                 C.Kpi("Source size", _human(m.get("source", {}).get("bytes", 0)),
                       m.get("source", {}).get("file", "")[:28], accent=P.neutral)]
    else:
        d = ctx.metrics.get("dataset", {})
        cards = [C.Kpi("Rows processed", f"{d.get('transactions', 0):,}", "in-memory pipeline", accent=P.accent)]
    if q:
        s = q["summary"]
        cards.append(C.Kpi("Contract checks", f"{s['pass']}/{len(q['checks'])}", f"{s['warn']} warnings · "
                           f"{s['fail']} failures", accent=P.good if q["passed"] else P.bad,
                           delta="passed" if q["passed"] else "blocked", direction="up" if q["passed"] else "down"))
    if m:
        cards.append(C.Kpi("Pipeline version", m.get("pipeline_version", "-"), f"config {m.get('config_hash', '')[:8]}",
                           accent=P.tiers["Low"]))
        cards.append(C.Kpi("Mode", m.get("mode", "-").title(), "labelled" if m.get("has_labels") else "unlabelled",
                           accent=P.tiers["High"]))
    st.markdown(C.kpi_bento(cards), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(C.panel_title("Lineage", "Each stage writes an atomic, typed Parquet artefact; the run is skipped "
                                  "when the source hash and configuration are unchanged"), unsafe_allow_html=True)
        st.graphviz_chart(L.lineage_dot(m, q, ctx.metrics, P), width="stretch")

    a, b = st.columns([1.1, 1], gap="medium")
    if m and m.get("stages"):
        with a, st.container(border=True):
            st.markdown(C.panel_title("Stage timings", "Out-of-core on a laptop: DuckDB spills to disk, scoring "
                                      "streams in 400k-row batches"), unsafe_allow_html=True)
            st.plotly_chart(L.stage_timings(m["stages"], P), config=PLOT)
    if q:
        with (b if m else a), st.container(border=True):
            st.markdown(C.panel_title(f"Data contract · {q['contract']}",
                                      f"{q['rows']:,} rows checked in one scan · errors block the run, warnings are "
                                      "reported"), unsafe_allow_html=True)
            checks = pd.DataFrame(q["checks"])
            html = "".join(
                f"<div class='stat-row'><span>{C.status_badge(r.status)} &nbsp;{r.description}</span>"
                f"<b>{r.failed_rows:,}</b></div>" for r in checks.itertuples())
            st.markdown(f"<div class='stat-rows' style='max-height:420px;overflow:auto'>{html}</div>",
                        unsafe_allow_html=True)
            with st.expander("Check predicates (SQL)"):
                st.dataframe(checks[["name", "severity", "predicate", "failed_rows", "fail_rate", "status"]],
                             hide_index=True, column_config={
                                 "fail_rate": st.column_config.NumberColumn(format="percent")})

    if m:
        with st.container(border=True):
            st.markdown(C.panel_title("Run manifest", "Everything needed to reproduce or audit this run"),
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="medium")
            src = m.get("source", {})
            c1.markdown(C.stat_rows([("Source", src.get("file", "-")),
                                     ("SHA-256", src.get("sha256", "-")[:24] + "…"),
                                     ("Source bytes", _human(src.get("bytes", 0))),
                                     ("Created", m.get("created_at", "-")),
                                     ("Config hash", m.get("config_hash", "-"))]), unsafe_allow_html=True)
            c2.markdown(C.stat_rows([(k, str(v)) for k, v in m.get("versions", {}).items()]), unsafe_allow_html=True)
            outs = []
            for name, rel in m.get("outputs", {}).items():
                path = ctx.ds.root / rel
                size = _human(path.stat().st_size) if path.exists() else "-"
                outs.append({"Artefact": name, "Path": rel, "Size": size})
            st.dataframe(pd.DataFrame(outs), hide_index=True)

    with st.container(border=True):
        st.markdown(C.panel_title("Data dictionary", "Columns of the scored (gold) table"), unsafe_allow_html=True)
        path: Path = ctx.source
        sch = _schema(path.as_posix(), path.stat().st_mtime)
        sch["description"] = sch["column_name"].map(DICTIONARY).fillna("")
        st.dataframe(sch.rename(columns={"column_name": "Column", "column_type": "Type", "description": "Meaning"}),
                     hide_index=True, height=360)

    with st.expander("Re-run or extend the pipeline", icon=":material/terminal:"):
        st.code("python -m src.paysim                      # PaySim: incremental, skips if nothing changed\n"
                "python -m src.paysim --force              # rebuild every stage\n"
                "python -m src.paysim --evaluate-only      # re-run evaluation on existing gold data\n"
                "python -m src.paysim --mode score --source new.csv --out data/uploads/new   # score new data\n"
                "python -m src.pipeline                    # retail demo pipeline", language="bash")
