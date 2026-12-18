"""
What-if triage simulator.

Re-scores an already-scored dataset under different policy settings without
refitting the Isolation Forest:

* rule vs ML weight and tier cut-offs  -> `model.compute_triage`
* IF contamination                     -> `model.ml_flag_from_raw` on the stored raw score
* structuring band [$low, $high)       -> re-runs the DuckDB controls on the base columns
* analyst minutes per case             -> capacity / hours-saved maths in `model.evaluate`

Everything is deterministic, so a saved scenario always reproduces the same numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src import model, rules, schema

DEFAULT_RULES = rules.RuleConfig()
DEFAULT_TRIAGE = model.TriageConfig()


@dataclass(frozen=True)
class Scenario:
    """A complete, validated set of what-if parameters."""

    name: str = "Baseline"
    rule_weight: float = DEFAULT_TRIAGE.rule_weight
    ml_only_weight: float = DEFAULT_TRIAGE.ml_only_weight
    contamination: float = DEFAULT_TRIAGE.contamination
    critical_threshold: float = DEFAULT_TRIAGE.critical_threshold
    high_threshold: float = DEFAULT_TRIAGE.high_threshold
    medium_threshold: float = DEFAULT_TRIAGE.medium_threshold
    structuring_low: float = DEFAULT_RULES.structuring_low
    structuring_high: float = DEFAULT_RULES.structuring_high
    minutes_per_case: int = DEFAULT_TRIAGE.minutes_per_case

    def triage_config(self) -> model.TriageConfig:
        return model.TriageConfig(
            contamination=self.contamination, rule_weight=self.rule_weight,
            ml_only_weight=self.ml_only_weight, critical_threshold=self.critical_threshold,
            high_threshold=self.high_threshold, medium_threshold=self.medium_threshold,
            minutes_per_case=self.minutes_per_case,
        )

    def rule_config(self) -> rules.RuleConfig:
        return rules.RuleConfig(structuring_low=self.structuring_low,
                                structuring_high=self.structuring_high)

    def band_changed(self) -> bool:
        return (self.structuring_low, self.structuring_high) != (
            DEFAULT_RULES.structuring_low, DEFAULT_RULES.structuring_high)

    def validate(self) -> Scenario:
        self.triage_config()   # raises ValueError on an invalid combination
        self.rule_config()
        return self


@dataclass
class SimulationResult:
    scenario: Scenario
    scored: pd.DataFrame
    metrics: dict
    notes: list[str] = field(default_factory=list)

    def row(self) -> dict:
        """One flat row for the scenario comparison table."""
        comp = {r["approach"]: r for r in self.metrics["comparison"]}
        tri, ml = comp["Combined score"], comp["Unusual-activity detector"]
        q = self.metrics["queue"]
        tiers = self.metrics["risk_tiers"]
        return {
            "Scenario": self.scenario.name,
            "Rule weight": self.scenario.rule_weight,
            "Contamination": self.scenario.contamination,
            "High cut-off": self.scenario.high_threshold,
            "Structuring band": f"${self.scenario.structuring_low:,.0f}-${self.scenario.structuring_high:,.0f}",
            "Min / case": self.scenario.minutes_per_case,
            "Critical": tiers["Critical"]["count"],
            "High": tiers["High"]["count"],
            "Priority queue": q["triage_priority_queue"],
            "Rule alerts": q["static_rules_queue"],
            "Triage precision": tri["precision"],
            "Triage recall": tri["recall"],
            "Triage F1": tri["f1"],
            "IF flagged": ml["flagged"],
            "Queue reduction %": q["queue_reduction_pct"],
            "Hours saved": q["analyst_hours_saved"],
        }


def _base_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in [*schema.CANONICAL_COLUMNS, *schema.LABEL_COLUMNS] if c in df.columns]


def rerun_controls(scored: pd.DataFrame, rule_cfg: rules.RuleConfig) -> pd.DataFrame:
    """Recompute the SQL control outputs for a new rule configuration, keeping row order."""
    base = scored[_base_columns(scored)]
    ruled = rules.apply_rules(base, rule_cfg, validate=False)
    keep = ["txn_id", *rules.RULE_OUTPUT_COLUMNS]
    fresh = ruled[keep].set_index("txn_id").reindex(scored["txn_id"]).reset_index(drop=True)
    out = scored.reset_index(drop=True).copy()
    for col in rules.RULE_OUTPUT_COLUMNS:
        out[col] = fresh[col].to_numpy()
    return out


def simulate(scored: pd.DataFrame, scenario: Scenario,
             ruled_override: pd.DataFrame | None = None,
             with_reasons: bool = False) -> SimulationResult:
    """Re-score `scored` under `scenario`.

    `ruled_override` lets a caller pass controls already recomputed for the scenario's
    band (the UI caches them), skipping the DuckDB pass. Audit rationale is only
    regenerated when `with_reasons=True` because it is the slowest step.
    """
    scenario.validate()
    if scored is None or scored.empty:
        raise ValueError("No scored transactions to simulate on.")
    if "ml_raw_score" not in scored.columns:
        raise ValueError("Scored data has no ml_raw_score column - re-run the pipeline.")

    notes: list[str] = []
    if ruled_override is not None:
        df = ruled_override.reset_index(drop=True).copy()
    elif scenario.band_changed():
        df = rerun_controls(scored, scenario.rule_config())
    else:
        df = scored.reset_index(drop=True).copy()
    if scenario.band_changed():
        notes.append("Structuring band changed: SQL controls re-run; the Isolation Forest is not refit "
                     "(its near-$10k feature keeps the standard band).")

    cfg = scenario.triage_config()
    df["ml_flag"] = model.ml_flag_from_raw(df["ml_raw_score"].to_numpy(), cfg.contamination)
    df = model.compute_triage(df, cfg)
    if with_reasons:
        df = model.add_audit_reasons(df)
    else:
        df["is_exception"] = ((df["rule_flag"] == 1) | (df["ml_flag"] == 1)
                              | (df["risk_tier"] != "Low")).astype("int8")
    return SimulationResult(scenario=scenario, scored=df, metrics=model.evaluate(df, cfg), notes=notes)


def threshold_curve(scored: pd.DataFrame, thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """Priority-queue size, precision and recall for every possible High cut-off.

    Uses the (already simulated) triage score, so it shows the trade-off a reviewer
    makes by moving the High threshold with all other settings held fixed.
    """
    if thresholds is None:
        thresholds = np.arange(30, 96, 1, dtype=float)
    score = scored["triage_score"].to_numpy(float)
    has_labels = "ground_truth_anomaly" in scored.columns
    y = scored["ground_truth_anomaly"].to_numpy(int) if has_labels else None
    total_pos = int(y.sum()) if has_labels else 0
    rows = []
    for t in thresholds:
        flagged = score >= t
        n = int(flagged.sum())
        row = {"threshold": float(t), "queue": n, "precision": None, "recall": None}
        if has_labels:
            tp = int((flagged & (y == 1)).sum())
            row["precision"] = tp / n if n else None
            row["recall"] = tp / total_pos if total_pos else None
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_to_dict(s: Scenario) -> dict:
    return asdict(s)
