"""
Silver layer: canonical schema, behavioural features and mobile-money controls in SQL.

Everything is one DuckDB statement over the bronze Parquet, so the 6.3M-row
dataset is processed out-of-core (DuckDB spills to disk under its memory limit).

Time: PaySim `step` is an hour index, so `timestamp = 2026-10-01 00:00 + (step - 1) h`.
Payer accounts almost never repeat in PaySim, so behavioural history is built on the
*recipient* side (mule detection): inflows in the trailing 24 steps and all prior activity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

BASE_TIMESTAMP = "2026-10-01 00:00:00"
TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")


@dataclass(frozen=True)
class MobileRuleConfig:
    """Documented control parameters for the mobile-money pack."""

    large_transfer_threshold: float = 200_000.0   # the incumbent's stated reporting line
    fan_in_min: int = 3                            # inflows to one recipient ...
    fan_in_window_steps: int = 24                  # ... inside any 24 hourly steps
    drain_tolerance: float = 0.01                  # $ tolerance for "entire balance moved"
    train_end_step: int = 300                      # days 1-12.5  -> model fitting
    valid_end_step: int = 360                      # days 12.5-15 -> threshold selection
    # steps > valid_end_step are the untouched out-of-time test set (days 16-31)

    def __post_init__(self) -> None:
        checks = {
            "large_transfer_threshold > 0": self.large_transfer_threshold > 0,
            "fan_in_min >= 2": self.fan_in_min >= 2,
            "fan_in_window_steps >= 1": self.fan_in_window_steps >= 1,
            "0 < train_end_step < valid_end_step": 0 < self.train_end_step < self.valid_end_step,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"Invalid MobileRuleConfig: {bad}")

    def to_dict(self) -> dict:
        return asdict(self)


BEHAVIOUR_FEATURES = [
    "amount", "log_amount", "is_transfer", "is_cash_out", "is_payment", "is_cash_in", "is_debit",
    "hour_of_day", "dest_is_merchant", "dest_fanin_24h", "dest_amount_24h", "dest_prior_txns",
]
BALANCE_FEATURES = [
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "amount_to_balance",
    "orig_drained", "orig_balance_error", "dest_balance_error", "dest_zero_both",
]
FULL_FEATURES = BEHAVIOUR_FEATURES + BALANCE_FEATURES

RULE_COLUMNS = ["rule_account_drain", "rule_dest_not_credited", "rule_large_transfer", "rule_mule_fan_in"]
RULE_LABELS = {"rule_account_drain": "Account emptied", "rule_dest_not_credited": "Money never arrived",
               "rule_large_transfer": "Large transfer", "rule_mule_fan_in": "Possible money mule"}


def silver_sql(source: str, cfg: MobileRuleConfig = MobileRuleConfig(), score_only: bool = False) -> str:
    """The full silver statement over `source` (a table name or a `read_parquet(...)` call).

    `score_only=True` puts every row in the `test` split (new data scored by saved models).
    """
    w = int(cfg.fan_in_window_steps) - 1
    split = ("'test'" if score_only else
             f"CASE WHEN step <= {int(cfg.train_end_step)} THEN 'train' "
             f"WHEN step <= {int(cfg.valid_end_step)} THEN 'valid' ELSE 'test' END")
    tol = float(cfg.drain_tolerance)
    return f"""
WITH base AS (
    SELECT
        row_id,
        'PS' || lpad(CAST(row_id AS VARCHAR), 8, '0')           AS txn_id,
        step,
        TIMESTAMP '{BASE_TIMESTAMP}' + to_hours(CAST(step - 1 AS BIGINT)) AS timestamp,
        nameOrig                                                 AS account_id,
        nameDest                                                 AS counterparty_id,
        type                                                     AS merchant_category,
        amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
        CAST(isFraud AS TINYINT)                                 AS ground_truth_anomaly,
        CAST(isFlaggedFraud AS TINYINT)                          AS incumbent_flag,
        CAST(type IN ('TRANSFER', 'CASH_OUT') AS TINYINT)        AS is_outflow
    FROM {source}
),
recipient AS (
    SELECT *,
        -- mule fan-in: transfers / cash-outs into the same recipient in the trailing window
        SUM(is_outflow) OVER w_day                               AS dest_fanin_24h,
        SUM(amount)     OVER w_day                               AS dest_amount_24h,
        COUNT(*) OVER (PARTITION BY counterparty_id ORDER BY step
                       RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS dest_prior_txns
    FROM base
    WINDOW w_day AS (PARTITION BY counterparty_id ORDER BY step
                     RANGE BETWEEN {w} PRECEDING AND CURRENT ROW)
),
features AS (
    SELECT *,
        ln(1 + greatest(amount, 0))                              AS log_amount,
        CAST((step - 1) % 24 AS INTEGER)                         AS hour_of_day,
        CAST((step - 1) // 24 + 1 AS INTEGER)                    AS day,
        CAST(merchant_category = 'TRANSFER' AS TINYINT)          AS is_transfer,
        CAST(merchant_category = 'CASH_OUT' AS TINYINT)          AS is_cash_out,
        CAST(merchant_category = 'PAYMENT' AS TINYINT)           AS is_payment,
        CAST(merchant_category = 'CASH_IN' AS TINYINT)           AS is_cash_in,
        CAST(merchant_category = 'DEBIT' AS TINYINT)             AS is_debit,
        CAST(counterparty_id LIKE 'M%' AS TINYINT)               AS dest_is_merchant,
        CASE WHEN oldbalanceOrg > 0 THEN least(amount / oldbalanceOrg, 100.0)
             WHEN amount > 0 THEN 100.0 ELSE 0.0 END             AS amount_to_balance,
        CAST(oldbalanceOrg > 0 AND newbalanceOrig = 0
             AND abs(oldbalanceOrg - amount) < {tol} AS TINYINT) AS orig_drained,
        CASE WHEN merchant_category = 'CASH_IN' THEN oldbalanceOrg + amount - newbalanceOrig
             ELSE oldbalanceOrg - amount - newbalanceOrig END    AS orig_balance_error,
        CASE WHEN counterparty_id LIKE 'M%' THEN 0.0
             WHEN merchant_category = 'CASH_IN' THEN oldbalanceDest - amount - newbalanceDest
             ELSE oldbalanceDest + amount - newbalanceDest END   AS dest_balance_error,
        CAST(counterparty_id LIKE 'C%' AND oldbalanceDest = 0 AND newbalanceDest = 0
             AND amount > 0 AS TINYINT)                          AS dest_zero_both,
        {split}                                                  AS split
    FROM recipient
),
controls AS (
    SELECT *,
        CAST(is_outflow = 1 AND orig_drained = 1 AS TINYINT)               AS rule_account_drain,
        CAST(is_outflow = 1 AND dest_zero_both = 1 AS TINYINT)             AS rule_dest_not_credited,
        CAST(merchant_category = 'TRANSFER'
             AND amount > {float(cfg.large_transfer_threshold)} AS TINYINT) AS rule_large_transfer,
        CAST(is_outflow = 1 AND dest_fanin_24h >= {int(cfg.fan_in_min)} AS TINYINT) AS rule_mule_fan_in
    FROM features
)
SELECT *,
    rule_account_drain + rule_dest_not_credited + rule_large_transfer + rule_mule_fan_in AS rule_count,
    CAST(rule_account_drain + rule_dest_not_credited + rule_large_transfer + rule_mule_fan_in > 0
         AS TINYINT)                                                         AS rule_flag,
    concat_ws('; ',
        CASE WHEN rule_account_drain = 1 THEN 'Account emptied' END,
        CASE WHEN rule_dest_not_credited = 1 THEN 'Money never arrived' END,
        CASE WHEN rule_large_transfer = 1 THEN 'Large transfer' END,
        CASE WHEN rule_mule_fan_in = 1 THEN 'Possible money mule' END)       AS rules_triggered
FROM controls
"""
