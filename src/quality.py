"""
Data contracts: declarative quality checks executed in DuckDB.

Each check is a SQL predicate that a *good* row satisfies, a severity, and the
failure rate it may tolerate. `run_contract` evaluates every check in one pass
per check over any DuckDB relation (a Parquet file, a CSV or a registered
DataFrame) and returns a JSON-serialisable report.

    error  -> the pipeline stops (`ContractViolation`) when the tolerance is breached
    warn   -> reported, never blocking (e.g. known simulator quirks)
    info   -> profiling facts worth surfacing to analysts
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import duckdb


@dataclass(frozen=True)
class Check:
    name: str
    predicate: str           # SQL boolean expression a valid row satisfies
    severity: str = "error"  # error | warn | info
    max_fail_rate: float = 0.0
    description: str = ""


class ContractViolation(RuntimeError):
    """Raised when an `error` check exceeds its tolerated failure rate."""

    def __init__(self, report: dict):
        failed = [c["name"] for c in report["checks"] if c["status"] == "fail"]
        super().__init__(f"Data contract '{report['contract']}' failed: {failed}")
        self.report = report


def run_contract(con: duckdb.DuckDBPyConnection, relation: str, name: str,
                 checks: list[Check], raise_on_error: bool = True) -> dict:
    """Evaluate `checks` against `relation` (a table, view or `read_parquet(...)` call)."""
    t0 = time.perf_counter()
    total = con.execute(f"SELECT COUNT(*) FROM {relation}").fetchone()[0]
    # One scan computes every failure count.
    exprs = ",\n".join(f"SUM(CASE WHEN COALESCE(({c.predicate}), FALSE) THEN 0 ELSE 1 END) AS c{i}"
                       for i, c in enumerate(checks))
    fails = con.execute(f"SELECT {exprs} FROM {relation}").fetchone() if checks and total else [0] * len(checks)

    results = []
    for c, failed in zip(checks, fails, strict=False):
        failed = int(failed or 0)
        rate = failed / total if total else 0.0
        ok = rate <= c.max_fail_rate
        status = "pass" if ok else {"error": "fail", "warn": "warn", "info": "info"}[c.severity]
        results.append({**asdict(c), "failed_rows": failed, "fail_rate": round(rate, 6), "status": status})

    summary = {s: sum(r["status"] == s for r in results) for s in ("pass", "warn", "fail", "info")}
    report = {"contract": name, "rows": int(total), "checks": results, "summary": summary,
              "passed": summary["fail"] == 0, "seconds": round(time.perf_counter() - t0, 3)}
    if raise_on_error and not report["passed"]:
        raise ContractViolation(report)
    return report


# --------------------------------------------------------------------------- #
# Contracts
# --------------------------------------------------------------------------- #
PAYSIM_TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")

PAYSIM_RAW = [
    Check("row_id_unique", "rid_dupes = 1", description="Every line in the file has its own ID."),
    *[Check(f"{c}_not_null", f"{c} IS NOT NULL", description=f"`{c}` is never blank.")
      for c in ("step", "type", "amount", "nameOrig", "nameDest", "oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest", "isFraud")],
    Check("type_in_domain", "type IN (" + ", ".join(f"'{t}'" for t in PAYSIM_TYPES) + ")",
          description="Every payment type is one of the five known types."),
    Check("amount_non_negative", "amount >= 0", description="No payment amount is below zero."),
    Check("balances_non_negative",
          "oldbalanceOrg >= 0 AND newbalanceOrig >= 0 AND oldbalanceDest >= 0 AND newbalanceDest >= 0",
          description="No balance is below zero."),
    Check("step_in_range", "step BETWEEN 1 AND 744", description="Every payment falls inside the 31-day month."),
    Check("label_binary", "isFraud IN (0, 1) AND isFlaggedFraud IN (0, 1)",
          description="The fraud markers are always 0 or 1."),
    Check("payer_id_format", "regexp_full_match(nameOrig, '[C][0-9]+')",
          description="Money is always sent by a customer (ID starts with C)."),
    Check("recipient_id_format", "regexp_full_match(nameDest, '[CM][0-9]+')",
          description="Money goes to a customer (C...) or a shop (M...)."),
    Check("fraud_only_in_transfer_cashout", "isFraud = 0 OR type IN ('TRANSFER', 'CASH_OUT')",
          severity="warn", description="Fraud only shows up in transfers and cash withdrawals."),
    Check("payer_ledger_reconciles",
          "type NOT IN ('TRANSFER', 'CASH_OUT') OR abs(oldbalanceOrg - amount - newbalanceOrig) < 0.01",
          severity="warn", max_fail_rate=0.0,
          description="The sender's balance drops by exactly the amount sent (often not true in PaySim)."),
    Check("merchant_balances_untracked",
          "NOT (nameDest LIKE 'M%') OR (oldbalanceDest = 0 AND newbalanceDest = 0)",
          severity="info", description="Shop balances are not recorded in PaySim (expected)."),
]

RETAIL_RAW = [
    Check("txn_id_unique", "rid_dupes = 1", description="Every payment has its own ID."),
    *[Check(f"{c}_not_null", f"{c} IS NOT NULL", description=f"`{c}` is never blank.")
      for c in ("txn_id", "account_id", "timestamp", "amount", "channel", "country")],
    Check("amount_positive", "amount > 0", description="Every amount is above zero."),
    Check("is_foreign_binary", "is_foreign IN (0, 1)", description="The paid-abroad marker is always 0 or 1."),
    Check("channel_in_domain", "channel IN ('POS', 'Online', 'Mobile', 'ATM', 'Wire', 'Branch')",
          description="Every way of paying is a known one."),
    Check("country_iso2", "regexp_full_match(country, '[A-Z]{2}')",
          description="Countries use two-letter codes (like US)."),
    Check("label_binary", "ground_truth_anomaly IN (0, 1)", description="The known-fraud marker is always 0 or 1."),
    Check("amount_below_1m", "amount < 1000000", severity="warn",
          description="No single payment is above $1 million."),
]
