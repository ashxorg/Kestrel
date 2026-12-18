"""Data Checks: how the data was prepared, how long it took, quality checks, run record and column guide."""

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
    "txn_id": "Payment ID",
    "row_id": "Which line of the original file this payment came from",
    "step": "Hour number in PaySim (1 = the first hour)",
    "timestamp": "When the payment happened",
    "account_id": "Account that sent the money",
    "counterparty_id": "Who received it: a person (C...) or a shop (M...)",
    "merchant_category": "Payment type (PaySim) or kind of shop (sample bank data)",
    "amount": "Amount in US dollars",
    "oldbalanceOrg": "Sender's balance before the payment",
    "newbalanceOrig": "Sender's balance after the payment",
    "oldbalanceDest": "Receiver's balance before the payment",
    "newbalanceDest": "Receiver's balance after the payment",
    "log_amount": "Payment size on a compressed scale (helps the AI)", "hour_of_day": "Hour of the day (0-23)",
    "day": "Day of the month (1-31)",
    "is_transfer": "1 if it is a transfer", "is_cash_out": "1 if it is a cash withdrawal",
    "is_payment": "1 if it is a payment to a shop", "is_cash_in": "1 if it is a deposit",
    "is_debit": "1 if it is a debit", "is_outflow": "1 if money leaves as a transfer or withdrawal",
    "dest_is_merchant": "1 if the receiver is a shop",
    "rule_account_drain": "Rule: the sender's whole balance left at once",
    "rule_dest_not_credited": "Rule: the receiver's balance never went up",
    "rule_large_transfer": "Rule: a transfer above the large-transfer limit",
    "rule_mule_fan_in": "Rule: the receiver got 3 or more transfers or withdrawals in 24 hours",
    "ground_truth_anomaly": "1 if the payment really was fraud (used only to measure accuracy, never by the AI)",
    "incumbent_flag": "PaySim's own simple fraud flag (transfers over $200k)",
    "split": "Which part of the test it belongs to: learning, tuning or test days",
    "dest_fanin_24h": "Transfers or withdrawals the receiver got in the last 24 hours",
    "dest_amount_24h": "Money the receiver got in the last 24 hours",
    "dest_prior_txns": "How many payments the receiver had before this one",
    "amount_to_balance": "Payment amount compared with the sender's balance",
    "orig_drained": "1 if the sender's balance went to zero",
    "orig_balance_error": "Sender's balance didn't add up after the payment",
    "dest_balance_error": "Receiver's balance didn't add up after the payment",
    "dest_zero_both": "Receiver's balance was zero before and after",
    "rule_count": "How many rules were broken",
    "rule_flag": "1 if any rule was broken",
    "rules_triggered": "Names of the rules that were broken",
    "rule_severity": "Rule strength from 0 to 100 (how badly rules were broken)",
    "ml_fraud_prob": "AI's estimated chance this is fraud (0 to 1)",
    "ml_fraud_score": "AI fraud score (0-100)",
    "ml_behaviour_score": "AI fraud score without balance information (0-100)",
    "ml_raw_score": "Unusual-activity detector's raw reading",
    "ml_anomaly_score": "How unusual the payment looks (0-100)",
    "ml_flag": "1 if the unusual-activity detector raised an alert",
    "gb_flag": "1 if the AI fraud model raised an alert",
    "triage_score": "Overall risk score (0-100) combining rules and AI",
    "risk_tier": "Risk level: Critical, High, Medium or Low",
    "priority_flag": "1 if the risk level is Critical or High",
    "is_exception": "1 if anything flagged this payment",
    "audit_reason": "Plain-English reason it was flagged, with the next step",
    "anomaly_type": "What kind of fraud it was (test data only)",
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


@guarded("Data Checks")
def render(ctx: Ctx) -> None:
    P, m, q = ctx.P, ctx.manifest, ctx.quality
    st.markdown(C.page_hero("Data checks",
                            "Where every number comes from: the steps the data goes through, the quality checks it "
                            "must pass before anything else happens, and how long each step took.",
                            kicker="Behind the scenes"), unsafe_allow_html=True)
    if m:
        total = m.get("seconds", 0)
        rows = m.get("rows", {}).get("bronze", 0)
        cards = [C.Kpi("Payments processed", f"{rows:,}", "raw → cleaned → final", accent=P.accent),
                 C.Kpi("Total time", f"{total / 60:,.1f}", f"{rows / max(total, 1):,.0f} payments a second",
                       unit="min", accent=P.tiers["Medium"]),
                 C.Kpi("File size", _human(m.get("source", {}).get("bytes", 0)),
                       m.get("source", {}).get("file", "")[:28], accent=P.neutral)]
    else:
        d = ctx.metrics.get("dataset", {})
        cards = [C.Kpi("Payments processed", f"{d.get('transactions', 0):,}", "processed in one go",
                       accent=P.accent)]
    if q:
        s = q["summary"]
        cards.append(C.Kpi("Quality checks passed", f"{s['pass']}/{len(q['checks'])}", f"{s['warn']} warnings · "
                           f"{s['fail']} failures", accent=P.good if q["passed"] else P.bad,
                           delta="good to use" if q["passed"] else "stopped",
                           direction="up" if q["passed"] else "down"))
    if m:
        cards.append(C.Kpi("Version", m.get("pipeline_version", "-"), f"settings ID {m.get('config_hash', '')[:8]}",
                           accent=P.tiers["Low"]))
        mode = {"train": "Learned", "score": "Checked"}.get(m.get("mode", ""), m.get("mode", "-").title())
        cards.append(C.Kpi("AI", mode, "trained on this data" if m.get("mode") == "train"
                           else "used an existing AI", accent=P.tiers["High"]))
    st.markdown(C.kpi_bento(cards), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(C.panel_title("The steps the data goes through", "Each step saves its result; if nothing "
                                  "changed since last time, the work is skipped"), unsafe_allow_html=True)
        st.graphviz_chart(L.lineage_dot(m, q, ctx.metrics, P), width="stretch")

    a, b = st.columns([1.1, 1], gap="medium")
    if m and m.get("stages"):
        with a, st.container(border=True):
            st.markdown(C.panel_title("How long each step took", "Runs on an ordinary laptop by working through the "
                                      "data in chunks"), unsafe_allow_html=True)
            st.plotly_chart(L.stage_timings(m["stages"], P), config=PLOT)
    if q:
        with (b if m else a), st.container(border=True):
            st.markdown(C.panel_title("Quality checks",
                                      f"{q['rows']:,} payments checked · a failed check stops everything, a warning is "
                                      "just reported · number = payments with the problem"), unsafe_allow_html=True)
            checks = pd.DataFrame(q["checks"])
            html = "".join(
                f"<div class='stat-row'><span>{C.status_badge(r.status)} &nbsp;{r.description}</span>"
                f"<b>{r.failed_rows:,}</b></div>" for r in checks.itertuples())
            st.markdown(f"<div class='stat-rows' style='max-height:420px;overflow:auto'>{html}</div>",
                        unsafe_allow_html=True)
            with st.expander("For technical readers: the exact checks"):
                st.dataframe(checks[["name", "severity", "predicate", "failed_rows", "fail_rate", "status"]],
                             hide_index=True, column_config={
                                 "fail_rate": st.column_config.NumberColumn(format="percent")})

    if m:
        with st.container(border=True):
            st.markdown(C.panel_title("Run record", "Everything needed to repeat or audit this run"),
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="medium")
            src = m.get("source", {})
            c1.markdown(C.stat_rows([("File", src.get("file", "-")),
                                     ("File fingerprint", src.get("sha256", "-")[:24] + "…"),
                                     ("File size", _human(src.get("bytes", 0))),
                                     ("Created", m.get("created_at", "-")),
                                     ("Settings ID", m.get("config_hash", "-"))]), unsafe_allow_html=True)
            c2.markdown(C.stat_rows([(k, str(v)) for k, v in m.get("versions", {}).items()]), unsafe_allow_html=True)
            outs = []
            for name, rel in m.get("outputs", {}).items():
                path = ctx.ds.root / rel
                size = _human(path.stat().st_size) if path.exists() else "-"
                outs.append({"Saved result": name, "File": rel, "Size": size})
            st.dataframe(pd.DataFrame(outs), hide_index=True)

    with st.container(border=True):
        st.markdown(C.panel_title("What each column means", "Every column in the final results"),
                    unsafe_allow_html=True)
        path: Path = ctx.source
        sch = _schema(path.as_posix(), path.stat().st_mtime)
        sch["description"] = sch["column_name"].map(DICTIONARY).fillna("")
        st.dataframe(sch.rename(columns={"column_name": "Column", "column_type": "Kind of value",
                                         "description": "Meaning"}),
                     hide_index=True, height=360)

    with st.expander("For technical readers: run the steps again", icon=":material/terminal:"):
        st.code("python -m src.paysim                      # PaySim: skips anything that hasn't changed\n"
                "python -m src.paysim --force              # redo every step\n"
                "python -m src.paysim --evaluate-only      # redo only the accuracy test\n"
                "python -m src.paysim --mode score --source new.csv --out data/uploads/new   # check a new file\n"
                "python -m src.pipeline                    # sample bank data", language="bash")
