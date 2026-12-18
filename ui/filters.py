"""Sidebar filter model, kept pure (no Streamlit) so it can be unit-tested. Pack-aware."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.packs import RETAIL, Pack

ML_ONLY = "Flagged by AI only (no rule broken)"
# Older label spellings still accepted (saved sessions, tests, earlier versions).
_LEGACY = {"Velocity Spike": "rule_velocity_spike", "Amount Outlier": "rule_amount_outlier",
           "Velocity": "rule_velocity_spike", "Amount outlier": "rule_amount_outlier",
           "Structuring": "rule_structuring"}


def rule_filters(pack: Pack = RETAIL) -> dict[str, str]:
    """Sidebar label -> control column for a pack."""
    return {c.label: c.column for c in pack.controls}


RULE_FILTERS = rule_filters(RETAIL)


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
            labels.append("Risk levels: " + ", ".join(self.tiers))
        if self.rules:
            labels.append("Rules: " + ", ".join(self.rules))
        if self.min_score > 0:
            labels.append(f"Risk score at least {self.min_score:g}")
        if self.foreign_only:
            labels.append("Paid abroad only")
        if self.account_query:
            labels.append(f"Account contains {self.account_query}")
        return labels


def apply_filters(df: pd.DataFrame, f: Filters, pack: Pack = RETAIL) -> pd.DataFrame:
    """Return the filtered view, sorted by triage score (highest first)."""
    mask = pd.Series(True, index=df.index)
    if f.exceptions_only:
        mask &= df["is_exception"].eq(1)
    if f.tiers:  # empty selection = all tiers (mirrors the rule filter)
        mask &= df["risk_tier"].astype(str).isin(f.tiers)
    mask &= df["triage_score"].ge(f.min_score)
    if f.rules:
        lookup = {**_LEGACY, **rule_filters(pack)}
        rule_mask = pd.Series(False, index=df.index)
        for label in f.rules:
            if label == ML_ONLY:
                model = df["ml_flag"].eq(1)
                if "gb_flag" in df.columns:
                    model |= df["gb_flag"].eq(1)
                rule_mask |= df["rule_flag"].eq(0) & model
            elif lookup.get(label) in df.columns:
                rule_mask |= df[lookup[label]].eq(1)
        mask &= rule_mask
    if f.foreign_only and "is_foreign" in df.columns:
        mask &= df["is_foreign"].eq(1)
    q = f.account_query.strip()
    if q:
        hit = pd.Series(False, index=df.index)
        for col in pack.account_columns:
            if col in df.columns:
                hit |= df[col].astype(str).str.contains(q, case=False, regex=False)
        mask &= hit
    return df[mask].sort_values(["triage_score", "txn_id"], ascending=[False, True])
