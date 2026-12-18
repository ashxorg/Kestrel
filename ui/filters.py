"""Sidebar filter model, kept pure (no Streamlit) so it can be unit-tested."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

RULE_FILTERS = {
    "Velocity Spike": "rule_velocity_spike",
    "Amount Outlier": "rule_amount_outlier",
    "Structuring": "rule_structuring",
}
ML_ONLY = "ML-only (no rule fired)"


@dataclass
class Filters:
    tiers: list[str] = field(default_factory=lambda: ["Critical", "High", "Medium"])
    rules: list[str] = field(default_factory=list)
    min_score: float = 0.0
    foreign_only: bool = False
    account_query: str = ""
    exceptions_only: bool = True

    def active_labels(self) -> list[str]:
        labels = []
        if self.tiers and set(self.tiers) != {"Critical", "High", "Medium", "Low"}:
            labels.append("Tiers: " + ", ".join(self.tiers))
        if self.rules:
            labels.append("Rules: " + ", ".join(self.rules))
        if self.min_score > 0:
            labels.append(f"Triage >= {self.min_score:g}")
        if self.foreign_only:
            labels.append("Foreign only")
        if self.account_query:
            labels.append(f"Account ~ {self.account_query}")
        return labels


def apply_filters(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Return the filtered view, sorted by triage score (highest first)."""
    mask = pd.Series(True, index=df.index)
    if f.exceptions_only:
        mask &= df["is_exception"].eq(1)
    if f.tiers:  # empty selection = all tiers (mirrors the rule filter)
        mask &= df["risk_tier"].astype(str).isin(f.tiers)
    mask &= df["triage_score"].ge(f.min_score)
    if f.rules:
        rule_mask = pd.Series(False, index=df.index)
        for label in f.rules:
            if label == ML_ONLY:
                rule_mask |= df["rule_flag"].eq(0) & df["ml_flag"].eq(1)
            elif label in RULE_FILTERS:
                rule_mask |= df[RULE_FILTERS[label]].eq(1)
        mask &= rule_mask
    if f.foreign_only:
        mask &= df["is_foreign"].eq(1)
    q = f.account_query.strip()
    if q:
        mask &= df["account_id"].astype(str).str.contains(q, case=False, regex=False)
    return df[mask].sort_values(["triage_score", "txn_id"], ascending=[False, True])
