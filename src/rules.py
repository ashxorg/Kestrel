"""
DuckDB SQL compliance control rules.

Each control is written as an auditable SQL CTE using window functions over a
per-account, time-ordered partition. Timestamps are converted to integer epoch
*milliseconds* so time-based windows can be expressed as exact
`RANGE BETWEEN n PRECEDING` frames, the same pattern used in production
transaction-monitoring SQL.

Controls
--------
rule_velocity_spike   4+ transactions from one account inside any 10-minute window.
rule_amount_outlier   amount > 3x the account's trailing 30-day average, only once
                      the account has a minimum baseline of 5 prior transactions.
rule_structuring      3+ transactions in the half-open band [$9,000, $10,000) from one
                      account inside any 24-hour window (threshold splitting under $10k).

"Any window" semantics
----------------------
A trailing count (`RANGE BETWEEN w PRECEDING AND CURRENT ROW`) only lights up on
the *last* transaction of a burst. To flag every member of the burst, a second
window looks *forward* from each row (`RANGE BETWEEN CURRENT ROW AND w FOLLOWING`)
and asks whether any later anchor within w closed a qualifying window.
Row t sits inside window [s - w, s]  <=>  s sits inside [t, t + w], so this is
exact, not an approximation.

Hardening notes
---------------
* `epoch_ms()` is used instead of `CAST(epoch(ts) AS BIGINT)`: the cast *rounds*
  fractional seconds (00:00:00.6 -> 00:00:01), silently shifting window edges.
* The structuring band is half-open (`>= low AND < high`) so values such as
  $9,999.995 cannot slip between `9999.99` and `10000`.
* CTEs join on an internal surrogate key (`_rid`), never on `txn_id`, so duplicate
  business identifiers can never fan out the joins.

Usage
-----
    python -m src.rules        # reads data/transactions.parquet, writes data/transactions_ruled.parquet
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from src.schema import validate_transactions

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_IN = DATA_DIR / "transactions.parquet"
DEFAULT_OUT = DATA_DIR / "transactions_ruled.parquet"

RULE_COLUMNS = ["rule_velocity_spike", "rule_amount_outlier", "rule_structuring"]
RULE_LABELS = {
    "rule_velocity_spike": "Burst of payments",
    "rule_amount_outlier": "Unusually large amount",
    "rule_structuring": "Split payments under $10k",
}
RULE_OUTPUT_COLUMNS = [
    "txns_trailing_10m", "velocity_peak_10m", "prior_avg_amount", "prior_txn_count",
    "near_ctr_trailing_24h", "near_ctr_peak_24h", *RULE_COLUMNS, "rule_count", "rule_flag",
    "rules_triggered",
]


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
    structuring_low: float = 9_000.00     # inclusive
    structuring_high: float = 10_000.00   # exclusive (the reporting threshold itself)

    def __post_init__(self) -> None:
        checks = {
            "velocity_window_s": self.velocity_window_s >= 1,
            "velocity_min_txns": self.velocity_min_txns >= 2,
            "amount_lookback_s": self.amount_lookback_s >= 1,
            "amount_multiplier": self.amount_multiplier > 0,
            "amount_min_baseline": self.amount_min_baseline >= 1,
            "structuring_window_s": self.structuring_window_s >= 1,
            "structuring_min_txns": self.structuring_min_txns >= 1,
            "structuring band": 0 <= self.structuring_low < self.structuring_high,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"Invalid RuleConfig parameter(s): {bad}")


def build_rules_sql(cfg: RuleConfig = RuleConfig(), source: str = "transactions") -> str:
    """Return the full control-testing SQL statement for the given configuration."""
    # Frame offsets must be literals in SQL; values come from a validated, typed
    # dataclass (never free-text user input). Windows are in milliseconds; "- 1"
    # makes the inclusive frame mean strictly "within N minutes".
    vw = int(cfg.velocity_window_s) * 1000 - 1
    sw = int(cfg.structuring_window_s) * 1000 - 1
    lb = int(cfg.amount_lookback_s) * 1000
    low, high = float(cfg.structuring_low), float(cfg.structuring_high)

    return f"""
    -- ---------------------------------------------------------------------
    -- 0. Base: integer epoch milliseconds enable exact RANGE time windows
    -- ---------------------------------------------------------------------
    WITH base AS (
        SELECT
            t.*,
            epoch_ms(CAST(t.timestamp AS TIMESTAMP)) AS ts_ms
        FROM {source} AS t
    ),

    -- ---------------------------------------------------------------------
    -- 1. VELOCITY SPIKE: 4+ txns per account inside a 10-minute window
    -- ---------------------------------------------------------------------
    velocity_trailing AS (
        SELECT
            _rid,
            account_id,
            ts_ms,
            COUNT(*) OVER (
                PARTITION BY account_id
                ORDER BY ts_ms
                RANGE BETWEEN {vw} PRECEDING AND CURRENT ROW
            ) AS txns_trailing_10m
        FROM base
    ),
    velocity AS (
        SELECT
            _rid,
            txns_trailing_10m,
            -- Largest 10-minute window that contains this row: the max trailing count of
            -- any transaction in the next 10 minutes (each closes a window holding this row).
            MAX(txns_trailing_10m) OVER (
                PARTITION BY account_id
                ORDER BY ts_ms
                RANGE BETWEEN CURRENT ROW AND {vw} FOLLOWING
            ) AS velocity_peak_10m
        FROM velocity_trailing
    ),

    -- ---------------------------------------------------------------------
    -- 2. AMOUNT OUTLIER: amount > 3x trailing 30-day account average
    --    (prior rows only, so the transaction never inflates its own baseline)
    -- ---------------------------------------------------------------------
    amount_baseline AS (
        SELECT
            _rid,
            amount,
            AVG(amount) OVER prior_30d  AS prior_avg_amount,
            COUNT(*)    OVER prior_30d  AS prior_txn_count
        FROM base
        WINDOW prior_30d AS (
            PARTITION BY account_id
            ORDER BY ts_ms
            RANGE BETWEEN {lb} PRECEDING AND 1 PRECEDING
        )
    ),
    amount_outlier AS (
        SELECT
            _rid,
            prior_avg_amount,
            prior_txn_count,
            CASE
                WHEN prior_txn_count >= {cfg.amount_min_baseline}
                 AND amount > {float(cfg.amount_multiplier)} * prior_avg_amount
                THEN 1 ELSE 0
            END AS rule_amount_outlier
        FROM amount_baseline
    ),

    -- ---------------------------------------------------------------------
    -- 3. STRUCTURING: 3+ txns in [$9,000, $10,000) inside 24 hours
    -- ---------------------------------------------------------------------
    near_threshold AS (
        SELECT
            _rid,
            account_id,
            ts_ms,
            CASE WHEN amount >= {low} AND amount < {high} THEN 1 ELSE 0 END AS is_near_ctr
        FROM base
    ),
    structuring_trailing AS (
        SELECT
            *,
            SUM(is_near_ctr) OVER (
                PARTITION BY account_id
                ORDER BY ts_ms
                RANGE BETWEEN {sw} PRECEDING AND CURRENT ROW
            ) AS near_ctr_trailing_24h
        FROM near_threshold
    ),
    structuring AS (
        SELECT
            _rid,
            near_ctr_trailing_24h,
            -- Most near-threshold txns in any 24h window containing this row.
            MAX(near_ctr_trailing_24h) OVER (
                PARTITION BY account_id
                ORDER BY ts_ms
                RANGE BETWEEN CURRENT ROW AND {sw} FOLLOWING
            ) AS near_ctr_peak_24h,
            is_near_ctr
        FROM structuring_trailing
    ),

    -- ---------------------------------------------------------------------
    -- 4. Consolidate control outcomes per transaction (joined on surrogate key)
    -- ---------------------------------------------------------------------
    combined AS (
        SELECT
            b.* EXCLUDE (ts_ms),
            CAST(v.txns_trailing_10m AS INTEGER)       AS txns_trailing_10m,
            CAST(v.velocity_peak_10m AS INTEGER)       AS velocity_peak_10m,
            a.prior_avg_amount,
            CAST(a.prior_txn_count AS INTEGER)         AS prior_txn_count,
            CAST(s.near_ctr_trailing_24h AS INTEGER)   AS near_ctr_trailing_24h,
            CAST(s.near_ctr_peak_24h AS INTEGER)       AS near_ctr_peak_24h,
            CAST(v.velocity_peak_10m >= {cfg.velocity_min_txns} AS TINYINT) AS rule_velocity_spike,
            CAST(a.rule_amount_outlier AS TINYINT)     AS rule_amount_outlier,
            -- Only near-threshold rows can be part of a structuring pattern.
            CAST(s.is_near_ctr = 1 AND s.near_ctr_peak_24h >= {cfg.structuring_min_txns}
                 AS TINYINT)                           AS rule_structuring
        FROM base b
        JOIN velocity       v USING (_rid)
        JOIN amount_outlier a USING (_rid)
        JOIN structuring    s USING (_rid)
    )
    SELECT
        * EXCLUDE (_rid),
        CAST(rule_velocity_spike + rule_amount_outlier + rule_structuring AS TINYINT) AS rule_count,
        CAST((rule_velocity_spike + rule_amount_outlier + rule_structuring) > 0 AS TINYINT) AS rule_flag,
        concat_ws('; ',
            CASE WHEN rule_velocity_spike = 1 THEN '{RULE_LABELS["rule_velocity_spike"]}' END,
            CASE WHEN rule_amount_outlier = 1 THEN '{RULE_LABELS["rule_amount_outlier"]}' END,
            CASE WHEN rule_structuring    = 1 THEN '{RULE_LABELS["rule_structuring"]}'    END
        ) AS rules_triggered
    FROM combined
    ORDER BY timestamp, _rid
    """


def apply_rules(transactions: pd.DataFrame | str | Path,
                cfg: RuleConfig = RuleConfig(),
                con: duckdb.DuckDBPyConnection | None = None,
                validate: bool = True) -> pd.DataFrame:
    """Run all SQL controls and return the transactions with rule outputs attached.

    `transactions` may be a DataFrame or a path to a Parquet file. Input is passed
    through `schema.validate_transactions` first unless `validate=False`.
    """
    if isinstance(transactions, (str, Path)):
        path = Path(transactions)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python -m src.generate_data` first.")
        transactions = pd.read_parquet(path)
    df = validate_transactions(transactions).df if validate else transactions.copy()
    df = df.reset_index(drop=True)
    df["_rid"] = range(len(df))

    own_con = con is None
    con = con or duckdb.connect(database=":memory:")
    try:
        con.register("transactions_src", df)
        con.execute("CREATE OR REPLACE TEMP TABLE transactions AS SELECT * FROM transactions_src")
        con.unregister("transactions_src")
        out = con.execute(build_rules_sql(cfg)).df()
    finally:
        if own_con:
            con.close()
    return out


def rule_summary(ruled: pd.DataFrame) -> pd.DataFrame:
    """Per-control flag counts and (when labels exist) precision against ground truth."""
    has_labels = "ground_truth_anomaly" in ruled.columns
    rows = []
    for col in [*RULE_COLUMNS, "rule_flag"]:
        flagged = ruled[col] == 1
        n = int(flagged.sum())
        row = {"control": RULE_LABELS.get(col, "ANY RULE"), "flagged": n}
        if has_labels:
            tp = int((flagged & (ruled["ground_truth_anomaly"] == 1)).sum())
            row.update(true_positives=tp, precision=tp / n if n else 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def main(in_path: Path = DEFAULT_IN, out_path: Path = DEFAULT_OUT) -> pd.DataFrame:
    ruled = apply_rules(in_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ruled.to_parquet(out_path, index=False)

    print(f"Applied {len(RULE_COLUMNS)} SQL controls to {len(ruled):,} transactions")
    print(rule_summary(ruled).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if "ground_truth_anomaly" in ruled.columns:
        gt = ruled["ground_truth_anomaly"] == 1
        print("\nRecall of static rules by injected anomaly type:")
        recall = ruled[gt].groupby("anomaly_type")["rule_flag"].mean().sort_values(ascending=False)
        for name, val in recall.items():
            print(f"  - {name:<16} {val:6.1%}")
    print(f"Saved -> {Path(out_path).name}")
    return ruled


if __name__ == "__main__":
    main()
