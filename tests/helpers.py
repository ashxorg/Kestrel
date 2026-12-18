"""Test helpers shared across test modules."""

from __future__ import annotations

import pandas as pd


def make_txns(rows: list[tuple], **extra) -> pd.DataFrame:
    """Minimal transaction frame from (account_id, timestamp, amount) tuples."""
    df = pd.DataFrame(rows, columns=["account_id", "timestamp", "amount"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
    df.insert(0, "txn_id", [f"T{i:04d}" for i in range(len(df))])
    defaults = dict(merchant_category="Retail", country="CA", channel="POS", is_foreign=0,
                    ground_truth_anomaly=0, anomaly_type="none")
    defaults.update(extra)
    for col, val in defaults.items():
        df[col] = val
    return df
