"""
What-if simulator for the mobile-money pack.

Re-scores the out-of-time test window (gold/whatif.parquet) under a new policy
without refitting any model:

* rule vs model weight, ML-only weight and tier cut-offs  -> `models.triage`
* large-transfer threshold and mule fan-in minimum        -> controls recomputed in numpy
* gradient-boosting alert threshold                        -> `gb_flag`
* Isolation Forest alert rate                              -> quantile of the stored raw score
* analyst minutes per case                                 -> capacity maths

The account-drain and ledger-break controls depend on balance fields that are not
policy levers, so they are carried over unchanged. Everything is deterministic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.paysim.models import MobileTriageConfig, rule_severity, triage
from src.paysim.transform import MobileRuleConfig

_T, _R = MobileTriageConfig(), MobileRuleConfig()


@dataclass(frozen=True)
class MobileScenario:
    name: str = "Baseline"
    rule_weight: float = _T.rule_weight
    ml_only_weight: float = _T.ml_only_weight
    critical_threshold: float = _T.critical_threshold
    high_threshold: float = _T.high_threshold
    medium_threshold: float = _T.medium_threshold
    large_transfer_threshold: float = _R.large_transfer_threshold
    fan_in_min: int = _R.fan_in_min
    gb_threshold: float | None = None          # None = keep the threshold chosen on validation
    if_alert_rate: float | None = None         # None = keep the training-window IF threshold
    minutes_per_case: int = _T.minutes_per_case

    def triage_config(self) -> MobileTriageConfig:
        return MobileTriageConfig(rule_weight=self.rule_weight, ml_only_weight=self.ml_only_weight,
                                  critical_threshold=self.critical_threshold, high_threshold=self.high_threshold,
                                  medium_threshold=self.medium_threshold, minutes_per_case=self.minutes_per_case)

    def rule_config(self) -> MobileRuleConfig:
        return MobileRuleConfig(large_transfer_threshold=self.large_transfer_threshold, fan_in_min=self.fan_in_min)

    def validate(self) -> "MobileScenario":
        self.triage_config()
        self.rule_config()
        if self.gb_threshold is not None and not 0 <= self.gb_threshold <= 100:
            raise ValueError("gb_threshold must be within 0-100")
        if self.if_alert_rate is not None and not 0 < self.if_alert_rate <= 0.5:
            raise ValueError("if_alert_rate must be within (0, 0.5]")
        return self


@dataclass
class MobileSimulationResult:
    scenario: MobileScenario
    scored: pd.DataFrame
    metrics: dict
    notes: list[str] = field(default_factory=list)

    def row(self) -> dict:
        comp = {r["approach"]: r for r in self.metrics["comparison"]}
        tri, q, tiers = comp["Combined Triage"], self.metrics["queue"], self.metrics["risk_tiers"]
        return {
            "Scenario": self.scenario.name,
            "Rule weight": self.scenario.rule_weight,
            "High cut-off": self.scenario.high_threshold,
            "Large transfer $": self.scenario.large_transfer_threshold,
            "Fan-in min": self.scenario.fan_in_min,
            "Min / case": self.scenario.minutes_per_case,
            "Critical": tiers["Critical"]["count"],
            "High": tiers["High"]["count"],
            "Priority queue": q["triage_priority_queue"],
            "Rule alerts": q["static_rules_queue"],
            "Triage precision": tri["precision"],
            "Triage recall": tri["recall"],
            "Triage F1": tri["f1"],
            "Value recall": tri.get("value_recall"),
            "Queue reduction %": q["queue_reduction_pct"],
            "Hours saved": q["analyst_hours_saved"],
        }


def _prf(y: np.ndarray | None, pred: np.ndarray, amount: np.ndarray) -> dict:
    flagged = int(pred.sum())
    if y is None:
        return {"precision": None, "recall": None, "f1": None, "flagged": flagged,
                "true_positives": None, "false_positives": None, "value_recall": None}
    tp = int((pred & (y == 1)).sum())
    fp, pos = flagged - tp, int(y.sum())
    p = tp / flagged if flagged else 0.0
    r = tp / pos if pos else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    fraud_value = float(amount[y == 1].sum())
    vr = float(amount[(y == 1) & pred].sum()) / fraud_value if fraud_value else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "flagged": flagged,
            "true_positives": tp, "false_positives": fp, "value_recall": round(vr, 4)}


def simulate_mobile(frame: pd.DataFrame, scenario: MobileScenario, gb_threshold: float,
                    if_threshold: float | None = None, cycle_days: float = 1.0) -> MobileSimulationResult:
    """Re-score the what-if slice under `scenario`. `gb_threshold` is the trained default."""
    scenario.validate()
    if frame is None or frame.empty:
        raise ValueError("No scored transactions to simulate on.")
    cfg, rules = scenario.triage_config(), scenario.rule_config()
    df = frame.reset_index(drop=True).copy()
    notes: list[str] = []

    amount = df["amount"].to_numpy(float)
    outflow = df["merchant_category"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    df["rule_large_transfer"] = ((df["merchant_category"] == "TRANSFER").to_numpy()
                                 & (amount > rules.large_transfer_threshold)).astype(np.int8)
    df["rule_mule_fan_in"] = (outflow & (df["dest_fanin_24h"].to_numpy() >= rules.fan_in_min)).astype(np.int8)
    df["rule_count"] = (df["rule_account_drain"] + df["rule_dest_not_credited"]
                        + df["rule_large_transfer"] + df["rule_mule_fan_in"]).astype(np.int8)
    df["rule_flag"] = (df["rule_count"] > 0).astype(np.int8)
    df["rule_severity"] = rule_severity(df, rules).round(1)

    gb_t = gb_threshold if scenario.gb_threshold is None else scenario.gb_threshold
    df["gb_flag"] = (df["ml_fraud_score"].to_numpy(float) >= gb_t).astype(np.int8)
    if scenario.if_alert_rate is not None:
        cut = float(np.quantile(df["ml_raw_score"].to_numpy(float), 1 - scenario.if_alert_rate))
        df["ml_flag"] = (df["ml_raw_score"].to_numpy(float) > cut).astype(np.int8)
        notes.append("Isolation Forest threshold re-derived on the test window (alert-rate lever).")
    elif if_threshold is not None:
        df["ml_flag"] = (df["ml_raw_score"].to_numpy(float) > if_threshold).astype(np.int8)

    score, tier = triage(df["rule_severity"].to_numpy(float), df["rule_flag"].to_numpy(),
                         df["ml_fraud_score"].to_numpy(float), cfg)
    df["triage_score"], df["risk_tier"] = score, tier
    df["priority_flag"] = np.isin(tier, ["Critical", "High"]).astype(np.int8)

    y = df["ground_truth_anomaly"].to_numpy(int) if "ground_truth_anomaly" in df else None
    comparison = []
    for name, col in (("Incumbent Flag", "incumbent_flag"), ("Static SQL Rules", "rule_flag"),
                      ("Isolation Forest", "ml_flag"), ("Gradient Boosting", "gb_flag"),
                      ("Combined Triage", "priority_flag")):
        if col in df:
            comparison.append({"approach": name, **_prf(y, df[col].to_numpy(bool), amount)})
    comp = {r["approach"]: r for r in comparison}
    rq, tq = comp["Static SQL Rules"]["flagged"], comp["Combined Triage"]["flagged"]
    hours = (rq - tq) * cfg.minutes_per_case / 60
    rfp, tfp = comp["Static SQL Rules"]["false_positives"], comp["Combined Triage"]["false_positives"]
    queue = {"static_rules_queue": rq, "triage_priority_queue": tq,
             "queue_reduction_pct": round((rq - tq) / rq * 100, 2) if rq else 0.0,
             "false_positive_reduction_pct": round((rfp - tfp) / rfp * 100, 2) if rfp else None,
             "minutes_per_case": cfg.minutes_per_case, "analyst_hours_saved": round(hours, 1),
             "cycle_days": cycle_days,
             "analyst_hours_saved_annualized": round(hours * 365 / max(cycle_days, 1e-9), 0)}
    counts = pd.Series(tier).value_counts()
    rates = (pd.Series(y).groupby(tier).mean() if y is not None else pd.Series(dtype=float))
    tiers = {t: {"count": int(counts.get(t, 0)),
                 "anomaly_rate": (round(float(rates[t]), 4) if t in rates.index else None)}
             for t in ["Critical", "High", "Medium", "Low"]}
    metrics = {"comparison": comparison, "queue": queue, "risk_tiers": tiers, "has_labels": y is not None}
    return MobileSimulationResult(scenario=scenario, scored=df, metrics=metrics, notes=notes)


def scenario_to_dict(s: MobileScenario) -> dict:
    return asdict(s)
