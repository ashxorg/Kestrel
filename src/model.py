"""
ML anomaly detection, combined risk-triage scoring, audit rationale and evaluation.

Stages
------
1. Feature engineering (DuckDB window functions over each account's history).
2. Unsupervised Isolation Forest -> `ml_anomaly_score` normalised to 0-100.
3. Rule severity: each control that fired is converted to a 0-100 severity using
   the *magnitude* of the breach (e.g. 6x vs 3.1x the baseline), not just 0/1.
4. Combined `triage_score` (0-100) and `risk_tier` (Critical / High / Medium / Low):
     * control fired   -> 70% rule severity + 30% ML anomaly score
     * no control fired -> ML anomaly score x 0.90 (ML-only escalation, discounted
                           because there is no deterministic control trigger)
5. Plain-English `audit_reason` for every flagged transaction.
6. Benchmark: Static SQL Rules vs Isolation Forest vs Combined Triage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_IN = DATA_DIR / "transactions_ruled.parquet"
SCORED_OUT = DATA_DIR / "scored_transactions.parquet"
METRICS_OUT = DATA_DIR / "metrics.json"

# Core features (required) + behavioural context features that give the model lift
# on subtle account-takeover patterns no single static rule can express.
CORE_FEATURES = [
    "amount",
    "log_amount",
    "ratio_to_account_avg",
    "txns_last_24h",
    "txns_last_10m",
    "is_foreign",
    "is_near_10k",
]
CONTEXT_FEATURES = [
    "txns_window_10m",   # transactions within +/-10 minutes (burst membership)
    "is_off_hours",      # 00:00-05:59 local
    "channel_rarity",    # 1 - share of the account's activity on this channel
    "foreign_rarity",    # 1 - share of the account's activity that is foreign (0 if domestic)
]
FEATURES = CORE_FEATURES + CONTEXT_FEATURES

RISK_TIERS = ["Critical", "High", "Medium", "Low"]
PRIORITY_TIERS = ["Critical", "High"]


@dataclass(frozen=True)
class TriageConfig:
    contamination: float = 0.025
    n_estimators: int = 300
    random_state: int = 42
    rule_weight: float = 0.70          # weight on rule severity when a control fired
    ml_only_weight: float = 0.90       # discount on ML score when no control fired
    critical_threshold: float = 85.0
    high_threshold: float = 65.0
    medium_threshold: float = 40.0
    minutes_per_case: int = 5          # analyst effort per manual review


# --------------------------------------------------------------------------- #
# 1. Feature engineering
# --------------------------------------------------------------------------- #
FEATURE_SQL = """
WITH base AS (
    SELECT *, CAST(epoch(timestamp) AS BIGINT) AS ts_epoch
    FROM ruled
),
account_profile AS (
    SELECT
        *,
        MEDIAN(amount)   OVER (PARTITION BY account_id)          AS account_typical_amount,
        AVG(is_foreign)  OVER (PARTITION BY account_id)          AS account_foreign_share,
        COUNT(*)         OVER (PARTITION BY account_id, channel) AS account_channel_txns,
        COUNT(*)         OVER (PARTITION BY account_id)          AS account_total_txns
    FROM base
)
SELECT
    * EXCLUDE (ts_epoch, account_channel_txns, account_total_txns, account_foreign_share),
    ln(1 + amount)                                               AS log_amount,
    -- Robust baseline: the account's median spend (insensitive to the anomalies themselves)
    amount / NULLIF(account_typical_amount, 0)                   AS ratio_to_account_avg,
    COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch
                   RANGE BETWEEN 86399 PRECEDING AND CURRENT ROW) AS txns_last_24h,
    COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch
                   RANGE BETWEEN 599 PRECEDING AND CURRENT ROW)   AS txns_last_10m,
    COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch
                   RANGE BETWEEN 599 PRECEDING AND 599 FOLLOWING) AS txns_window_10m,
    CASE WHEN amount BETWEEN 9000 AND 9999.99 THEN 1 ELSE 0 END  AS is_near_10k,
    CASE WHEN hour(timestamp) < 6 THEN 1 ELSE 0 END              AS is_off_hours,
    1 - account_channel_txns / account_total_txns                AS channel_rarity,
    CASE WHEN is_foreign = 1 THEN 1 - account_foreign_share ELSE 0 END AS foreign_rarity
FROM account_profile
ORDER BY timestamp, txn_id
"""


def engineer_features(ruled: pd.DataFrame) -> pd.DataFrame:
    """Attach model features to the rule-tested transactions."""
    with duckdb.connect(database=":memory:") as con:
        con.register("ruled", ruled)
        df = con.execute(FEATURE_SQL).df()
    int_cols = ["txns_last_24h", "txns_last_10m", "txns_window_10m", "is_near_10k", "is_off_hours"]
    df[int_cols] = df[int_cols].astype("int32")
    df["ratio_to_account_avg"] = df["ratio_to_account_avg"].fillna(1.0)
    return df


# --------------------------------------------------------------------------- #
# 2. Isolation Forest
# --------------------------------------------------------------------------- #
def normalize_scores(raw: np.ndarray) -> np.ndarray:
    """Min-max scale raw anomaly scores (higher = more anomalous) to 0-100."""
    raw = np.asarray(raw, dtype=float)
    span = raw.max() - raw.min()
    if span == 0:
        return np.zeros_like(raw)
    return np.clip(100.0 * (raw - raw.min()) / span, 0.0, 100.0)


def fit_isolation_forest(df: pd.DataFrame, cfg: TriageConfig = TriageConfig()
                         ) -> tuple[IsolationForest, np.ndarray, np.ndarray]:
    """Fit the detector; return (model, 0-100 anomaly score, binary ML flag)."""
    X = df[FEATURES].astype(float).to_numpy()
    model = IsolationForest(
        n_estimators=cfg.n_estimators,
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_jobs=-1,
    ).fit(X)
    raw = -model.score_samples(X)               # sklearn: lower = more abnormal -> flip sign
    ml_flag = (model.predict(X) == -1).astype("int8")
    return model, normalize_scores(raw), ml_flag


# --------------------------------------------------------------------------- #
# 3-4. Rule severity and combined triage
# --------------------------------------------------------------------------- #
def rule_severity(df: pd.DataFrame) -> pd.Series:
    """Magnitude-aware severity (0-100) of the strongest control breach.

    structuring     85 + 5 per near-threshold txn beyond 3 (regulatory, highest base)
    velocity spike  55 + 10 per txn beyond 4 inside the burst
    amount outlier  50 + 15 per 1x of excess above the 3x baseline multiple
    Each additional control that fires on the same transaction adds +10.
    """
    near = df["near_ctr_peak_24h"].clip(lower=3)
    sev_struct = np.minimum(100, 85 + 5 * (near - 3)) * df["rule_structuring"]

    burst = df["velocity_peak_10m"].clip(lower=4)
    sev_vel = np.minimum(90, 55 + 10 * (burst - 4)) * df["rule_velocity_spike"]

    prior_ratio = (df["amount"] / df["prior_avg_amount"]).replace([np.inf, -np.inf], np.nan)
    sev_amt = (np.minimum(90, 50 + 15 * (prior_ratio - 3).clip(lower=0)).fillna(0)
               * df["rule_amount_outlier"])

    strongest = np.maximum.reduce([sev_struct.to_numpy(), sev_vel.to_numpy(), sev_amt.to_numpy()])
    multi = 10 * (df["rule_count"].to_numpy() - 1).clip(min=0)
    return pd.Series(np.clip(strongest + multi, 0, 100), index=df.index, name="rule_severity")


def assign_tier(score: pd.Series | np.ndarray, cfg: TriageConfig = TriageConfig()) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    return np.select(
        [score >= cfg.critical_threshold, score >= cfg.high_threshold, score >= cfg.medium_threshold],
        ["Critical", "High", "Medium"],
        default="Low",
    )


def compute_triage(df: pd.DataFrame, cfg: TriageConfig = TriageConfig()) -> pd.DataFrame:
    """Add `rule_severity`, `triage_score` (0-100), `risk_tier` and `priority_flag`."""
    out = df.copy()
    out["rule_severity"] = rule_severity(out).round(1)
    blended = cfg.rule_weight * out["rule_severity"] + (1 - cfg.rule_weight) * out["ml_anomaly_score"]
    ml_only = cfg.ml_only_weight * out["ml_anomaly_score"]
    out["triage_score"] = np.clip(np.where(out["rule_flag"] == 1, blended, ml_only), 0, 100).round(1)
    out["risk_tier"] = assign_tier(out["triage_score"], cfg)
    out["priority_flag"] = out["risk_tier"].isin(PRIORITY_TIERS).astype("int8")
    return out


# --------------------------------------------------------------------------- #
# 5. Plain-English audit rationale
# --------------------------------------------------------------------------- #
TIER_ACTIONS = {
    "Critical": "Escalate to Level-2 investigations within 24h; assess for STR/SAR filing.",
    "High": "Priority analyst review; contact customer to verify activity.",
    "Medium": "Standard queue review; close with rationale if consistent with profile.",
    "Low": "Monitor; no immediate action required.",
}


def _ml_drivers(row: pd.Series) -> list[str]:
    """Translate the strongest behavioural deviations into reviewer language."""
    drivers = []
    if row["is_foreign"] == 1 and row["foreign_rarity"] >= 0.9:
        drivers.append(f"rare foreign activity ({row['country']})")
    if row["channel_rarity"] >= 0.8:
        drivers.append(f"seldom-used {row['channel']} channel")
    if row["is_off_hours"] == 1:
        drivers.append(f"off-hours timing ({pd.Timestamp(row['timestamp']):%H:%M})")
    if row["ratio_to_account_avg"] >= 2:
        drivers.append(f"{row['ratio_to_account_avg']:.1f}x typical spend")
    if row["txns_last_24h"] >= 8:
        drivers.append(f"{int(row['txns_last_24h'])} txns in 24h")
    return drivers


def generate_audit_reason(row: pd.Series) -> str:
    """Concise, evidence-based rationale an auditor can paste into a case file."""
    findings = []
    if row["rule_structuring"] == 1:
        findings.append(
            f"Structuring control: {int(row['near_ctr_peak_24h'])} txns of $9,000-$9,999 "
            f"within 24h, just below the $10k reporting threshold"
        )
    if row["rule_velocity_spike"] == 1:
        findings.append(f"Velocity control: {int(row['velocity_peak_10m'])} txns within 10 minutes")
    if row["rule_amount_outlier"] == 1:
        mult = row["amount"] / row["prior_avg_amount"]
        findings.append(
            f"Amount control: ${row['amount']:,.2f} is {mult:.1f}x the 30-day account "
            f"average of ${row['prior_avg_amount']:,.2f}"
        )

    drivers = _ml_drivers(row)
    ml_text = f"ML anomaly score {row['ml_anomaly_score']:.0f}/100"
    if drivers and (row["rule_flag"] == 0 or row["ml_flag"] == 1):
        ml_text += " driven by " + ", ".join(drivers[:3])
    if row["rule_flag"] == 0:
        findings.append("No static control fired; escalated by ML - " + ml_text)
    else:
        findings.append(ml_text)

    tier = row["risk_tier"]
    return (f"{tier.upper()} (triage {row['triage_score']:.0f}/100). "
            + "; ".join(findings) + ". Action: " + TIER_ACTIONS[tier])


def add_audit_reasons(df: pd.DataFrame) -> pd.DataFrame:
    """Populate `audit_reason` for every flagged transaction (any rule, ML flag, or Medium+ tier)."""
    out = df.copy()
    flagged = (out["rule_flag"] == 1) | (out["ml_flag"] == 1) | (out["risk_tier"] != "Low")
    out["is_exception"] = flagged.astype("int8")
    out["audit_reason"] = ""
    if flagged.any():
        out.loc[flagged, "audit_reason"] = out.loc[flagged].apply(generate_audit_reason, axis=1)
    return out


# --------------------------------------------------------------------------- #
# 6. Evaluation
# --------------------------------------------------------------------------- #
def _scores(y_true: pd.Series, y_pred: pd.Series, name: str) -> dict:
    y_pred = y_pred.astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    return {
        "approach": name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "flagged": int(y_pred.sum()),
        "true_positives": tp,
        "false_positives": int(y_pred.sum()) - tp,
    }


def evaluate(df: pd.DataFrame, cfg: TriageConfig = TriageConfig()) -> dict:
    """Benchmark static rules vs Isolation Forest vs combined triage against ground truth."""
    y = df["ground_truth_anomaly"].astype(int)
    rules = _scores(y, df["rule_flag"], "Static SQL Rules")
    ml = _scores(y, df["ml_flag"], "Isolation Forest")
    combined = _scores(y, df["priority_flag"], "Combined Triage")

    static_queue = rules["flagged"]
    triage_queue = combined["flagged"]
    reduction = (static_queue - triage_queue) / static_queue * 100 if static_queue else 0.0
    hours_saved = (static_queue - triage_queue) * cfg.minutes_per_case / 60
    fp_reduction = ((rules["false_positives"] - combined["false_positives"])
                    / rules["false_positives"] * 100) if rules["false_positives"] else 0.0

    gt = df[y == 1]
    by_type = {
        t: {
            "count": int(len(g)),
            "static_rules": round(float(g["rule_flag"].mean()), 4),
            "isolation_forest": round(float(g["ml_flag"].mean()), 4),
            "combined_triage": round(float(g["priority_flag"].mean()), 4),
        }
        for t, g in gt.groupby("anomaly_type")
    }

    tier_counts = df["risk_tier"].value_counts().reindex(RISK_TIERS, fill_value=0)
    tier_precision = (df.groupby("risk_tier")["ground_truth_anomaly"].mean()
                      .reindex(RISK_TIERS).fillna(0).round(4))

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "transactions": int(len(df)),
            "accounts": int(df["account_id"].nunique()),
            "ground_truth_anomalies": int(y.sum()),
            "anomaly_rate": round(float(y.mean()), 4),
            "start": str(pd.Timestamp(df["timestamp"].min()).date()),
            "end": str(pd.Timestamp(df["timestamp"].max()).date()),
        },
        "comparison": [rules, ml, combined],
        "queue": {
            "static_rules_queue": static_queue,
            "triage_priority_queue": triage_queue,
            "queue_reduction_pct": round(reduction, 2),
            "false_positive_reduction_pct": round(fp_reduction, 2),
            "minutes_per_case": cfg.minutes_per_case,
            "analyst_hours_saved": round(hours_saved, 2),
            "analyst_hours_saved_annualized": round(hours_saved * 12, 1),
            "additional_true_anomalies_caught": combined["true_positives"] - rules["true_positives"],
        },
        "recall_by_anomaly_type": by_type,
        "risk_tiers": {
            t: {"count": int(tier_counts[t]), "anomaly_rate": float(tier_precision[t])}
            for t in RISK_TIERS
        },
        "config": {**asdict(cfg), "features": FEATURES},
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def score_transactions(ruled: pd.DataFrame, cfg: TriageConfig = TriageConfig()
                       ) -> tuple[pd.DataFrame, dict]:
    """Full ML stage: features -> Isolation Forest -> triage -> rationale -> metrics."""
    df = engineer_features(ruled)
    _, ml_score, ml_flag = fit_isolation_forest(df, cfg)
    df["ml_anomaly_score"] = ml_score.round(2)
    df["ml_flag"] = ml_flag
    df = compute_triage(df, cfg)
    df = add_audit_reasons(df)
    return df, evaluate(df, cfg)


def save_outputs(scored: pd.DataFrame, metrics: dict,
                 scored_path: Path | None = None, metrics_path: Path | None = None) -> None:
    # Resolve defaults at call time so the module-level paths can be redirected (e.g. in tests).
    scored_path = Path(scored_path or SCORED_OUT)
    metrics_path = Path(metrics_path or METRICS_OUT)
    scored_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(scored_path, index=False)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2))


def main(in_path: Path = DEFAULT_IN) -> tuple[pd.DataFrame, dict]:
    if not Path(in_path).exists():
        raise FileNotFoundError(f"{in_path} not found - run `python -m src.rules` first.")
    scored, metrics = score_transactions(pd.read_parquet(in_path))
    save_outputs(scored, metrics)
    for row in metrics["comparison"]:
        print(f"{row['approach']:<18} P={row['precision']:.3f} R={row['recall']:.3f} "
              f"F1={row['f1']:.3f} flagged={row['flagged']:,}")
    return scored, metrics


if __name__ == "__main__":
    main()
