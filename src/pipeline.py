"""
End-to-end control-testing pipeline.

    generate synthetic ledger -> DuckDB SQL controls -> Isolation Forest + triage
    -> data/scored_transactions.parquet + data/metrics.json -> console summary

The run is deterministic (seed=42) and idempotent: re-running overwrites the four
artefacts atomically with identical content (only `metrics.generated_at` changes).

Usage
-----
    python -m src.pipeline                  # full run (regenerates data)
    python -m src.pipeline --skip-generate  # reuse data/transactions.parquet
    python -m src.pipeline --data-dir /tmp/out
"""

from __future__ import annotations

import argparse
import os
import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import generate_data, model, rules, schema

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRANSACTIONS = DATA_DIR / "transactions.parquet"
RULED = DATA_DIR / "transactions_ruled.parquet"


@dataclass(frozen=True)
class Artifacts:
    transactions: Path
    ruled: Path
    scored: Path
    metrics: Path

    @classmethod
    def in_dir(cls, data_dir: Path | str) -> "Artifacts":
        d = Path(data_dir)
        return cls(d / "transactions.parquet", d / "transactions_ruled.parquet",
                   d / "scored_transactions.parquet", d / "metrics.json")


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _rule(char: str = "-", width: int = 78) -> str:
    return char * width


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def print_summary(metrics: dict, scored: pd.DataFrame, elapsed: float,
                  arts: Artifacts | None = None) -> None:
    ds, q = metrics["dataset"], metrics["queue"]
    print()
    print(_rule("="))
    print(" BANK TRANSACTION ANOMALY & CONTROL-TESTING ENGINE - RUN SUMMARY")
    print(_rule("="))
    print(f" Population tested : {ds['transactions']:,} transactions | {ds['accounts']:,} accounts "
          f"| {ds['start']} -> {ds['end']}")
    if metrics.get("has_labels", True):
        print(f" Ground truth      : {ds['ground_truth_anomalies']:,} injected anomalies "
              f"({ds['anomaly_rate']:.2%})")
    else:
        print(" Ground truth      : none (precision/recall unavailable)")
    print(_rule())
    print(f" {'Approach':<20}{'Precision':>10}{'Recall':>9}{'F1':>8}{'Flagged':>10}{'FP':>8}")
    print(_rule())
    for r in metrics["comparison"]:
        print(f" {r['approach']:<20}{_fmt(r['precision'], '.3f'):>10}{_fmt(r['recall'], '.3f'):>9}"
              f"{_fmt(r['f1'], '.3f'):>8}{r['flagged']:>10,}{_fmt(r['false_positives'], ','):>8}")
    print(_rule())
    if metrics["recall_by_anomaly_type"]:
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
    if q.get("false_positive_reduction_pct") is not None:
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
    if arts is not None:
        root = DATA_DIR.parent

        def show(p: Path) -> str:
            return p.relative_to(root).as_posix() if p.resolve().is_relative_to(root) else str(p)

        print(f" Outputs: {show(arts.scored)} | {show(arts.metrics)}   ({elapsed:.1f}s)")
    print(_rule("="))


def quality_report(txns: pd.DataFrame, out: Path | None = None, verbose: bool = False) -> dict:
    """Run the retail data contract (one DuckDB scan) and optionally write quality.json."""
    import duckdb

    from src import quality

    checks = [c for c in quality.RETAIL_RAW
              if c.name != "label_binary" or "ground_truth_anomaly" in txns.columns]
    with duckdb.connect(database=":memory:") as con:
        con.register("raw", txns)
        rel = "(SELECT *, COUNT(*) OVER (PARTITION BY txn_id) AS rid_dupes FROM raw)"
        report = quality.run_contract(con, rel, "retail_raw", checks, raise_on_error=False)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        s = report["summary"]
        print(f"      Data contract: {s['pass']} passed, {s['warn']} warnings, {s['fail']} failed")
    return report


def run(skip_generate: bool = False, verbose: bool = True,
        data_dir: Path | str | None = None) -> tuple[pd.DataFrame, dict]:
    """Execute generate -> rules -> model and write all artefacts to `data_dir`."""
    t0 = time.perf_counter()
    if data_dir is None:
        # Module-level paths (overridable) keep `python -m src.pipeline` writing to ./data.
        arts = Artifacts(TRANSACTIONS, RULED, model.SCORED_OUT, model.METRICS_OUT)
    else:
        arts = Artifacts.in_dir(data_dir)

    if skip_generate and arts.transactions.exists():
        txns = pd.read_parquet(arts.transactions)
        if verbose:
            print(f"[1/3] Loaded {len(txns):,} transactions from {arts.transactions.name}")
    else:
        if skip_generate and verbose:
            print(f"      {arts.transactions.name} not found - generating it.")
        txns = generate_data.generate_transactions()
        _write_parquet_atomic(txns, arts.transactions)
        if verbose:
            print(f"[1/3] Generated {len(txns):,} synthetic transactions -> {arts.transactions.name}")

    quality_report(txns, arts.metrics.with_name("quality.json"), verbose=verbose)
    ruled = rules.apply_rules(txns)
    _write_parquet_atomic(ruled, arts.ruled)
    if verbose:
        print(f"[2/3] SQL controls fired on {int(ruled['rule_flag'].sum()):,} transactions "
              f"-> {arts.ruled.name}")

    scored, metrics = model.score_transactions(ruled)
    model.save_outputs(scored, metrics, arts.scored, arts.metrics)
    if verbose:
        print(f"[3/3] Isolation Forest + triage scored {len(scored):,} transactions "
              f"-> {arts.scored.name}, {arts.metrics.name}")
        print_summary(metrics, scored, time.perf_counter() - t0, arts)
    return scored, metrics


@dataclass
class ScoredDataset:
    scored: pd.DataFrame
    metrics: dict
    warnings: list[str]


def score_dataframe(raw: pd.DataFrame, mapping: dict[str, str | None] | None = None,
                    rule_cfg: rules.RuleConfig = rules.RuleConfig(),
                    triage_cfg: model.TriageConfig = model.TriageConfig(),
                    auto_map: bool = True) -> ScoredDataset:
    """Validate + score an arbitrary transaction table in memory (used for uploads).

    Pass `auto_map=False` with a complete `mapping` when a user has reviewed the
    column mapping, so a field they deliberately left unmapped stays unmapped.
    """
    validation = schema.validate_transactions(raw, mapping=mapping, auto_map=auto_map)
    ruled = rules.apply_rules(validation.df, rule_cfg, validate=False)
    scored, metrics = model.score_transactions(ruled, triage_cfg)
    return ScoredDataset(scored=scored, metrics=metrics, warnings=validation.warnings)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the end-to-end control-testing pipeline.")
    parser.add_argument("--skip-generate", action="store_true",
                        help="Reuse data/transactions.parquet if it exists.")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Write artefacts here instead of ./data.")
    args = parser.parse_args(argv)
    run(skip_generate=args.skip_generate, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
