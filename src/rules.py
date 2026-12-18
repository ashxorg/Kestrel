"""
DuckDB SQL compliance control rules.

Each control is written as an auditable SQL CTE using window functions over a
per-account, time-ordered partition. Timestamps are converted to integer epoch
seconds so time-based windows can be expressed as `RANGE BETWEEN n PRECEDING`
frames, the same pattern used in production transaction-monitoring SQL.

Controls
--------
rule_velocity_spike   4+ transactions from one account inside any 10-minute window.
rule_amount_outlier   amount > 3x the account's trailing 30-day average, only once
                      the account has a minimum baseline of 5 prior transactions.
rule_structuring      3+ transactions between $9,000 and $9,999.99 from one account
                      inside any 24-hour window (threshold splitting under $10k).

"Any window" semantics
----------------------
A trailing count (`RANGE BETWEEN w PRECEDING AND CURRENT ROW`) only lights up on
the *last* transaction of a burst. To flag every member of the burst, a second
window looks *forward* from each row (`RANGE BETWEEN CURRENT ROW AND w FOLLOWING`)
and asks whether any later anchor within w seconds closed a qualifying window.
Row t sits inside window [s - w, s]  <=>  s sits inside [t, t + w], so this is
exact, not an approximation.

Usage
-----
    python -m src.rules        # reads data/transactions.parquet, writes data/transactions_ruled.parquet
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_IN = DATA_DIR / "transactions.parquet"
DEFAULT_OUT = DATA_DIR / "transactions_ruled.parquet"

RULE_COLUMNS = ["rule_velocity_spike", "rule_amount_outlier", "rule_structuring"]
RULE_LABELS = {
    "rule_velocity_spike": "Velocity Spike",
    "rule_amount_outlier": "Amount Outlier",
    "rule_structuring": "Structuring",
}


@dataclass(frozen=True)
class RuleConfig:
    """Tunable control thresholds (documented control parameters)."""

    velocity_window_s: int = 600          # 10 minutes
    velocity_min_txns: int = 4
    amount_lookback_s: int = 30 * 86_400  # trailing 30 days
    amount_multiplier: float = 3.0
    amount_min_baseline: int = 5          # minimum prior txns before the rule can fire
    structuring_window_s: int = 86_400    # 24 hours
    structuring_min_txns: int = 3         # set to 2 for a stricter (noisier) control
    structuring_low: float = 9_000.00
    structuring_high: float = 9_999.99


def build_rules_sql(cfg: RuleConfig = RuleConfig(), source: str = "transactions") -> str:
    """Return the full control-testing SQL statement for the given configuration."""
    # Frame offsets must be literals in SQL; values come from a typed dataclass, not user input.
    vw = int(cfg.velocity_window_s) - 1      # inclusive frame -> strictly "within 10 minutes"
    sw = int(cfg.structuring_window_s) - 1
    lb = int(cfg.amount_lookback_s)

    return f"""
    -- ---------------------------------------------------------------------
    -- 0. Base: integer epoch seconds enable RANGE-based time windows
    -- ---------------------------------------------------------------------
    WITH base AS (
        SELECT
            t.*,
            CAST(epoch(t.timestamp) AS BIGINT) AS ts_epoch
        FROM {source} AS t
    ),

    -- ---------------------------------------------------------------------
    -- 1. VELOCITY SPIKE: 4+ txns per account inside a 10-minute window
    -- ---------------------------------------------------------------------
    velocity_trailing AS (
        SELECT
            txn_id,
            account_id,
            ts_epoch,
            COUNT(*) OVER (
                PARTITION BY account_id
                ORDER BY ts_epoch
                RANGE BETWEEN {vw} PRECEDING AND CURRENT ROW
            ) AS txns_trailing_10m
        FROM base
    ),
    velocity_peak AS (
        SELECT
            txn_id,
            txns_trailing_10m,
            -- Largest 10-minute window that contains this row: the max trailing count of
            -- any transaction in the next 10 minutes (each closes a window holding this row).
            MAX(txns_trailing_10m) OVER (
                PARTITION BY account_id
                ORDER BY ts_epoch
                RANGE BETWEEN CURRENT ROW AND {vw} FOLLOWING
            ) AS velocity_peak_10m
        FROM velocity_trailing
    ),
    velocity AS (
        SELECT
            *,
            CASE WHEN velocity_peak_10m >= {cfg.velocity_min_txns} THEN 1 ELSE 0 END
                AS rule_velocity_spike
        FROM velocity_peak
    ),

    -- ---------------------------------------------------------------------
    -- 2. AMOUNT OUTLIER: amount > 3x trailing 30-day account average
    --    (prior rows only, so the transaction never inflates its own baseline)
    -- ---------------------------------------------------------------------
    amount_baseline AS (
        SELECT
            txn_id,
            amount,
            AVG(amount) OVER prior_30d  AS prior_avg_amount,
            COUNT(*)    OVER prior_30d  AS prior_txn_count
        FROM base
        WINDOW prior_30d AS (
            PARTITION BY account_id
            ORDER BY ts_epoch
            RANGE BETWEEN {lb} PRECEDING AND 1 PRECEDING
        )
    ),
    amount_outlier AS (
        SELECT
            txn_id,
            prior_avg_amount,
            prior_txn_count,
            CASE
                WHEN prior_txn_count >= {cfg.amount_min_baseline}
                 AND amount > {cfg.amount_multiplier} * prior_avg_amount
                THEN 1 ELSE 0
            END AS rule_amount_outlier
        FROM amount_baseline
    ),

    -- ---------------------------------------------------------------------
    -- 3. STRUCTURING: 3+ txns in [$9,000, $9,999.99] inside 24 hours
    -- ---------------------------------------------------------------------
    near_threshold AS (
        SELECT
            txn_id,
            account_id,
            ts_epoch,
            CASE WHEN amount BETWEEN {cfg.structuring_low} AND {cfg.structuring_high}
                 THEN 1 ELSE 0 END AS is_near_ctr
        FROM base
    ),
    structuring_trailing AS (
        SELECT
            *,
            SUM(is_near_ctr) OVER (
                PARTITION BY account_id
                ORDER BY ts_epoch
                RANGE BETWEEN {sw} PRECEDING AND CURRENT ROW
            ) AS near_ctr_trailing_24h
        FROM near_threshold
    ),
    structuring_peak AS (
        SELECT
            txn_id,
            is_near_ctr,
            near_ctr_trailing_24h,
            -- Most near-threshold txns in any 24h window containing this row.
            MAX(near_ctr_trailing_24h) OVER (
                PARTITION BY account_id
                ORDER BY ts_epoch
                RANGE BETWEEN CURRENT ROW AND {sw} FOLLOWING
            ) AS near_ctr_peak_24h
        FROM structuring_trailing
    ),
    structuring AS (
        SELECT
            *,
            -- Only near-threshold rows can be part of a structuring pattern.
            is_near_ctr * CASE WHEN near_ctr_peak_24h >= {cfg.structuring_min_txns}
                               THEN 1 ELSE 0 END AS rule_structuring
        FROM structuring_peak
    ),

    -- ---------------------------------------------------------------------
    -- 4. Consolidate control outcomes per transaction
    -- ---------------------------------------------------------------------
    combined AS (
        SELECT
            b.* EXCLUDE (ts_epoch),
            v.txns_trailing_10m,
            v.velocity_peak_10m,
            a.prior_avg_amount,
            a.prior_txn_count,
            s.near_ctr_trailing_24h,
            s.near_ctr_peak_24h,
            CAST(v.rule_velocity_spike AS TINYINT) AS rule_velocity_spike,
            CAST(a.rule_amount_outlier AS TINYINT) AS rule_amount_outlier,
            CAST(s.rule_structuring    AS TINYINT) AS rule_structuring
        FROM base b
        JOIN velocity       v USING (txn_id)
        JOIN amount_outlier a USING (txn_id)
        JOIN structuring    s USING (txn_id)
    )
    SELECT
        *,
        CAST(rule_velocity_spike + rule_amount_outlier + rule_structuring AS TINYINT) AS rule_count,
        CAST((rule_velocity_spike + rule_amount_outlier + rule_structuring) > 0 AS TINYINT) AS rule_flag,
        concat_ws('; ',
            CASE WHEN rule_velocity_spike = 1 THEN '{RULE_LABELS["rule_velocity_spike"]}' END,
            CASE WHEN rule_amount_outlier = 1 THEN '{RULE_LABELS["rule_amount_outlier"]}' END,
            CASE WHEN rule_structuring    = 1 THEN '{RULE_LABELS["rule_structuring"]}'    END
        ) AS rules_triggered
    FROM combined
    ORDER BY timestamp, txn_id
    """


def apply_rules(transactions: pd.DataFrame | str | Path,
                cfg: RuleConfig = RuleConfig(),
                con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Run all SQL controls and return the transactions with rule outputs attached.

    `transactions` may be a DataFrame or a path to a Parquet file.
    """
    own_con = con is None
    con = con or duckdb.connect(database=":memory:")
    try:
        if isinstance(transactions, pd.DataFrame):
            con.register("transactions_src", transactions)
            con.execute("CREATE OR REPLACE TEMP TABLE transactions AS SELECT * FROM transactions_src")
            con.unregister("transactions_src")
        else:
            con.execute(
                "CREATE OR REPLACE TEMP TABLE transactions AS SELECT * FROM read_parquet(?)",
                [str(transactions)],
            )
        return con.execute(build_rules_sql(cfg)).df()
    finally:
        if own_con:
            con.close()


def rule_summary(ruled: pd.DataFrame) -> pd.DataFrame:
    """Per-control flag counts and precision against ground truth."""
    rows = []
    for col in RULE_COLUMNS + ["rule_flag"]:
        flagged = ruled[col] == 1
        tp = int((flagged & (ruled["ground_truth_anomaly"] == 1)).sum())
        n = int(flagged.sum())
        rows.append({
            "control": RULE_LABELS.get(col, "ANY RULE"),
            "flagged": n,
            "true_positives": tp,
            "precision": tp / n if n else 0.0,
        })
    return pd.DataFrame(rows)


def main(in_path: Path = DEFAULT_IN, out_path: Path = DEFAULT_OUT) -> pd.DataFrame:
    if not Path(in_path).exists():
        raise FileNotFoundError(f"{in_path} not found - run `python -m src.generate_data` first.")
    ruled = apply_rules(in_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ruled.to_parquet(out_path, index=False)

    print(f"Applied {len(RULE_COLUMNS)} SQL controls to {len(ruled):,} transactions")
    print(rule_summary(ruled).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    gt = ruled["ground_truth_anomaly"] == 1
    print("\nRecall of static rules by injected anomaly type:")
    recall = ruled[gt].groupby("anomaly_type")["rule_flag"].mean().sort_values(ascending=False)
    for name, val in recall.items():
        print(f"  - {name:<16} {val:6.1%}")
    print(f"Saved -> {Path(out_path).name}")
    return ruled


if __name__ == "__main__":
    main()
