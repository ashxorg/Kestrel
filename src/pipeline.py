"""
End-to-end control-testing pipeline.

    generate synthetic ledger -> DuckDB SQL controls -> Isolation Forest + triage
    -> data/scored_transactions.parquet + data/metrics.json -> console summary

Usage
-----
    python -m src.pipeline                  # full run (regenerates data)
    python -m src.pipeline --skip-generate  # reuse data/transactions.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src import generate_data, model, rules

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRANSACTIONS = DATA_DIR / "transactions.parquet"
RULED = DATA_DIR / "transactions_ruled.parquet"


def _rule(char: str = "-", width: int = 78) -> str:
    return char * width


def print_summary(metrics: dict, scored: pd.DataFrame, elapsed: float) -> None:
    ds, q = metrics["dataset"], metrics["queue"]
    print()
    print(_rule("="))
    print(" BANK TRANSACTION ANOMALY & CONTROL-TESTING ENGINE - RUN SUMMARY")
    print(_rule("="))
    print(f" Population tested : {ds['transactions']:,} transactions | {ds['accounts']:,} accounts "
          f"| {ds['start']} -> {ds['end']}")
    print(f" Ground truth      : {ds['ground_truth_anomalies']:,} injected anomalies "
          f"({ds['anomaly_rate']:.2%})")
    print(_rule())
    print(f" {'Approach':<20}{'Precision':>10}{'Recall':>9}{'F1':>8}{'Flagged':>10}{'FP':>8}")
    print(_rule())
    for r in metrics["comparison"]:
        print(f" {r['approach']:<20}{r['precision']:>10.3f}{r['recall']:>9.3f}{r['f1']:>8.3f}"
              f"{r['flagged']:>10,}{r['false_positives']:>8,}")
    print(_rule())
    print(" Recall by anomaly type      Rules     IForest   Triage")
    for name, v in metrics["recall_by_anomaly_type"].items():
        print(f"   {name:<24}{v['static_rules']:>8.1%}{v['isolation_forest']:>10.1%}"
              f"{v['combined_triage']:>9.1%}   (n={v['count']})")
    print(_rule())
    tiers = metrics["risk_tiers"]
    print(" Risk tiers        : " + " | ".join(f"{t} {v['count']:,}" for t, v in tiers.items()))
    print(f" Priority queue    : {q['static_rules_queue']:,} rule alerts -> "
          f"{q['triage_priority_queue']:,} Critical+High cases "
          f"({q['queue_reduction_pct']:.1f}% smaller)")
    print(f" False positives   : {q['false_positive_reduction_pct']:.1f}% fewer false-positive reviews")
    print(f" Analyst capacity  : {q['analyst_hours_saved']:.1f} h saved per 30-day cycle "
          f"(~{q['analyst_hours_saved_annualized']:.0f} h/yr @ {q['minutes_per_case']} min/case)")
    print(_rule())
    top = scored.nlargest(3, "triage_score")
    print(" Top exceptions:")
    for _, r in top.iterrows():
        print(f"   {r['txn_id']}  {r['account_id']}  ${r['amount']:>10,.2f}  "
              f"{r['risk_tier']:<8} {r['triage_score']:5.1f}")
    print(_rule())
    print(f" Outputs: {model.SCORED_OUT.relative_to(DATA_DIR.parent).as_posix()} | "
          f"{model.METRICS_OUT.relative_to(DATA_DIR.parent).as_posix()}   ({elapsed:.1f}s)")
    print(_rule("="))


def run(skip_generate: bool = False, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()

    if skip_generate and TRANSACTIONS.exists():
        txns = pd.read_parquet(TRANSACTIONS)
        if verbose:
            print(f"[1/3] Loaded {len(txns):,} transactions from {TRANSACTIONS.name}")
    else:
        txns = generate_data.generate_transactions()
        generate_data.save_transactions(txns, TRANSACTIONS)
        if verbose:
            print(f"[1/3] Generated {len(txns):,} synthetic transactions -> {TRANSACTIONS.name}")

    ruled = rules.apply_rules(TRANSACTIONS)
    ruled.to_parquet(RULED, index=False)
    if verbose:
        print(f"[2/3] SQL controls fired on {int(ruled['rule_flag'].sum()):,} transactions "
              f"-> {RULED.name}")

    scored, metrics = model.score_transactions(ruled)
    model.save_outputs(scored, metrics)
    if verbose:
        print(f"[3/3] Isolation Forest + triage scored {len(scored):,} transactions "
              f"-> {model.SCORED_OUT.name}, {model.METRICS_OUT.name}")
        print_summary(metrics, scored, time.perf_counter() - t0)
    return scored, metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the end-to-end control-testing pipeline.")
    parser.add_argument("--skip-generate", action="store_true",
                        help="Reuse data/transactions.parquet if it exists.")
    args = parser.parse_args(argv)
    run(skip_generate=args.skip_generate)


if __name__ == "__main__":
    main()
