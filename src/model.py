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
6. Benchmark: fixed rules vs the unusual-activity detector vs the combined score.
"""

from __future__ import annotations

import json
import os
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

    def __post_init__(self) -> None:
        checks = {
            "contamination in (0, 0.5]": 0 < self.contamination <= 0.5,
            "n_estimators >= 1": self.n_estimators >= 1,
            "rule_weight in [0, 1]": 0 <= self.rule_weight <= 1,
            "ml_only_weight in [0, 1]": 0 <= self.ml_only_weight <= 1,
            "0 <= medium <= high <= critical <= 100":
                0 <= self.medium_threshold <= self.high_threshold <= self.critical_threshold <= 100,
            "minutes_per_case >= 0": self.minutes_per_case >= 0,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"Invalid TriageConfig parameter(s): {bad}")


# --------------------------------------------------------------------------- #
# 1. Feature engineering
# --------------------------------------------------------------------------- #
FEATURE_SQL = """
WITH base AS (
    -- epoch_ms: exact integer milliseconds (CAST(epoch(ts) AS BIGINT) would round)
    SELECT *, epoch_ms(CAST(timestamp AS TIMESTAMP)) AS ts_ms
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
    * EXCLUDE (ts_ms, account_channel_txns, account_total_txns, account_foreign_share),
    ln(1 + greatest(amount, 0))                                  AS log_amount,
    -- Robust baseline: the account's median spend (insensitive to the anomalies themselves)
    amount / NULLIF(account_typical_amount, 0)                   AS ratio_to_account_avg,
    COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_ms
                   RANGE BETWEEN 86399999 PRECEDING AND CURRENT ROW)   AS txns_last_24h,
    COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_ms
                   RANGE BETWEEN 599999 PRECEDING AND CURRENT ROW)     AS txns_last_10m,
    COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_ms
                   RANGE BETWEEN 599999 PRECEDING AND 599999 FOLLOWING) AS txns_window_10m,
    CASE WHEN amount >= 9000 AND amount < 10000 THEN 1 ELSE 0 END AS is_near_10k,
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
    # A zero/undefined account median makes the ratio NaN/Inf: neutralise to 1x
    # (the absolute amount is still captured by `amount` / `log_amount`).
    ratio = df["ratio_to_account_avg"].replace([np.inf, -np.inf], np.nan)
    df["ratio_to_account_avg"] = ratio.fillna(1.0).astype(float)
    df[FEATURES] = sanitize_features(df[FEATURES])
    return df


def sanitize_features(X: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN/Inf so the Isolation Forest always receives finite input."""
    X = X.astype(float).replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median(numeric_only=True)).fillna(0.0)


# --------------------------------------------------------------------------- #
# 2. Isolation Forest
# --------------------------------------------------------------------------- #
def normalize_scores(raw: np.ndarray) -> np.ndarray:
    """Min-max scale raw anomaly scores (higher = more anomalous) to 0-100.

    NaN-safe: non-finite inputs are scored 0 (+Inf -> 100) and excluded from the
    scaling range, so one bad value can never turn the whole column into NaN.
    """
    raw = np.asarray(raw, dtype=float)
    out = np.zeros_like(raw)
    finite = np.isfinite(raw)
    if finite.sum() >= 2:
        lo, hi = raw[finite].min(), raw[finite].max()
        if hi > lo:
            out[finite] = 100.0 * (raw[finite] - lo) / (hi - lo)
    out[np.isposinf(raw)] = 100.0
    return np.clip(out, 0.0, 100.0)


def fit_isolation_forest(df: pd.DataFrame, cfg: TriageConfig = TriageConfig()
                         ) -> tuple[IsolationForest | None, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the detector; return (model, 0-100 score, binary ML flag, raw anomaly score).

    The flag is derived from the fitted `offset_` (identical to `predict() == -1`)
    instead of calling `predict`, which would recompute every tree path (~1.3s on 50k rows).
    """
    X = sanitize_features(df[FEATURES]).to_numpy()
    n = len(X)
    if n < 2:  # nothing to isolate against
        zeros = np.zeros(n)
        return None, zeros, zeros.astype("int8"), zeros
    model = IsolationForest(
        n_estimators=cfg.n_estimators,
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_jobs=-1,
    ).fit(X)
    scores = model.score_samples(X)             # sklearn: lower = more abnormal
    ml_flag = (scores < model.offset_).astype("int8")
    raw = -scores                               # flip sign: higher = more anomalous
    return model, normalize_scores(raw), ml_flag, raw


def ml_flag_from_raw(raw: np.ndarray, contamination: float) -> np.ndarray:
    """Re-derive the IF flag for any contamination without refitting.

    `score_samples` does not depend on contamination; sklearn sets
    offset_ = percentile(scores, 100 * c), and percentiles are symmetric under
    negation, so flag == raw > percentile(raw, 100 * (1 - c)).
    """
    raw = np.asarray(raw, dtype=float)
    if raw.size < 2:
        return np.zeros(raw.size, dtype="int8")
    return (raw > np.percentile(raw, 100.0 * (1.0 - contamination))).astype("int8")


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

    # A zero prior average makes the ratio +Inf, which correctly caps at max severity;
    # only an undefined baseline (NaN) contributes nothing.
    with np.errstate(divide="ignore", invalid="ignore"):
        prior_ratio = df["amount"].to_numpy(float) / df["prior_avg_amount"].to_numpy(float)
    prior_ratio = pd.Series(prior_ratio, index=df.index).replace(-np.inf, np.nan)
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
    "Critical": "Pass to the investigations team within 24 hours; consider reporting it to the authorities.",
    "High": "Review first; contact the customer to confirm the payment.",
    "Medium": "Review in the normal list; close it if it fits the customer's usual behaviour.",
    "Low": "Keep an eye on it; no action needed now.",
}


def _ml_drivers(row: pd.Series) -> list[str]:
    """Translate the strongest behavioural deviations into reviewer language."""
    drivers = []
    if row["is_foreign"] == 1 and row["foreign_rarity"] >= 0.9:
        drivers.append(f"rare payment abroad ({row['country']})")
    if row["channel_rarity"] >= 0.8:
        drivers.append(f"rarely used way of paying ({row['channel']})")
    if row["is_off_hours"] == 1:
        drivers.append(f"outside normal hours ({pd.Timestamp(row['timestamp']):%H:%M})")
    if row["ratio_to_account_avg"] >= 2:
        drivers.append(f"{row['ratio_to_account_avg']:.1f}x the usual spend")
    if row["txns_last_24h"] >= 8:
        drivers.append(f"{int(row['txns_last_24h'])} payments in 24 hours")
    return drivers


def generate_audit_reason(row: pd.Series) -> str:
    """A short, plain-English reason a reviewer can paste into a case file."""
    findings = []
    if row["rule_structuring"] == 1:
        findings.append(
            f"Split payments: {int(row['near_ctr_peak_24h'])} payments of $9,000-$9,999.99 "
            f"within 24 hours, just under the $10,000 reporting rule"
        )
    if row["rule_velocity_spike"] == 1:
        findings.append(f"Burst of payments: {int(row['velocity_peak_10m'])} payments within 10 minutes")
    if row["rule_amount_outlier"] == 1:
        avg = row["prior_avg_amount"]
        if pd.notna(avg) and avg > 0:
            findings.append(
                f"Unusually large amount: ${row['amount']:,.2f} is {row['amount'] / avg:.1f}x the account's "
                f"usual ${avg:,.2f}"
            )
        else:
            findings.append(
                f"Unusually large amount: ${row['amount']:,.2f} on an account that usually spends nothing"
            )

    drivers = _ml_drivers(row)
    ml_text = f"Unusual-activity score {row['ml_anomaly_score']:.0f}/100"
    if drivers and (row["rule_flag"] == 0 or row["ml_flag"] == 1):
        ml_text += " because of " + ", ".join(drivers[:3])
    if row["rule_flag"] == 0:
        findings.append("No rule was broken, but the AI spotted unusual activity - " + ml_text)
    else:
        findings.append(ml_text)

    tier = row["risk_tier"]
    return (f"{tier.upper()} risk (score {row['triage_score']:.0f}/100). "
            + "; ".join(findings) + ". Next step: " + TIER_ACTIONS[tier])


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


def _unlabelled_scores(y_pred: pd.Series, name: str) -> dict:
    return {"approach": name, "precision": None, "recall": None, "f1": None,
            "flagged": int(y_pred.astype(int).sum()), "true_positives": None,
            "false_positives": None}


def evaluate(df: pd.DataFrame, cfg: TriageConfig = TriageConfig()) -> dict:
    """Benchmark static rules vs Isolation Forest vs combined triage.

    Precision/recall need ground truth; without labels (e.g. an uploaded file) the
    same keys are returned with `None` values and queue/capacity metrics still computed.
    """
    has_labels = "ground_truth_anomaly" in df.columns
    if has_labels:
        y = df["ground_truth_anomaly"].astype(int)
        rules = _scores(y, df["rule_flag"], "Fixed rules")
        ml = _scores(y, df["ml_flag"], "Unusual-activity detector")
        combined = _scores(y, df["priority_flag"], "Combined score")
    else:
        rules = _unlabelled_scores(df["rule_flag"], "Fixed rules")
        ml = _unlabelled_scores(df["ml_flag"], "Unusual-activity detector")
        combined = _unlabelled_scores(df["priority_flag"], "Combined score")

    static_queue = rules["flagged"]
    triage_queue = combined["flagged"]
    reduction = (static_queue - triage_queue) / static_queue * 100 if static_queue else 0.0
    hours_saved = (static_queue - triage_queue) * cfg.minutes_per_case / 60
    if has_labels and rules["false_positives"]:
        fp_reduction = ((rules["false_positives"] - combined["false_positives"])
                        / rules["false_positives"] * 100)
    else:
        fp_reduction = None if not has_labels else 0.0

    by_type: dict = {}
    if has_labels:
        gt = df[y == 1]
        by_type = {
            str(t): {
                "count": len(g),
                "static_rules": round(float(g["rule_flag"].mean()), 4),
                "isolation_forest": round(float(g["ml_flag"].mean()), 4),
                "combined_triage": round(float(g["priority_flag"].mean()), 4),
            }
            for t, g in gt.groupby("anomaly_type")
        }

    tier_counts = df["risk_tier"].value_counts().reindex(RISK_TIERS, fill_value=0)
    if has_labels:
        rates = df.groupby("risk_tier")["ground_truth_anomaly"].mean().reindex(RISK_TIERS)
        tier_rate = {t: (None if pd.isna(rates[t]) else round(float(rates[t]), 4))
                     for t in RISK_TIERS}
    else:
        tier_rate = {t: None for t in RISK_TIERS}

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "has_labels": has_labels,
        "dataset": {
            "transactions": len(df),
            "accounts": int(df["account_id"].nunique()),
            "ground_truth_anomalies": int(y.sum()) if has_labels else None,
            "anomaly_rate": round(float(y.mean()), 4) if has_labels else None,
            "start": str(pd.Timestamp(df["timestamp"].min()).date()),
            "end": str(pd.Timestamp(df["timestamp"].max()).date()),
        },
        "comparison": [rules, ml, combined],
        "queue": {
            "static_rules_queue": static_queue,
            "triage_priority_queue": triage_queue,
            "queue_reduction_pct": round(reduction, 2),
            "false_positive_reduction_pct": None if fp_reduction is None else round(fp_reduction, 2),
            "minutes_per_case": cfg.minutes_per_case,
            "analyst_hours_saved": round(hours_saved, 2),
            "analyst_hours_saved_annualized": round(hours_saved * 12, 1),
            "additional_true_anomalies_caught": (combined["true_positives"] - rules["true_positives"])
                                                if has_labels else None,
        },
        "recall_by_anomaly_type": by_type,
        "risk_tiers": {t: {"count": int(tier_counts[t]), "anomaly_rate": tier_rate[t]}
                       for t in RISK_TIERS},
        "config": {**asdict(cfg), "features": FEATURES},
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def score_transactions(ruled: pd.DataFrame, cfg: TriageConfig = TriageConfig()
                       ) -> tuple[pd.DataFrame, dict]:
    """Full ML stage: features -> Isolation Forest -> triage -> rationale -> metrics."""
    if ruled is None or len(ruled) == 0:
        raise ValueError("No transactions to score.")
    df = engineer_features(ruled)
    _, ml_score, ml_flag, raw = fit_isolation_forest(df, cfg)
    df["ml_raw_score"] = raw            # kept so what-if analysis can re-threshold without refitting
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
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic writes: a reader (e.g. the dashboard) never sees a half-written file.
    tmp = scored_path.with_suffix(".parquet.tmp")
    scored.to_parquet(tmp, index=False)
    os.replace(tmp, scored_path)
    tmp = metrics_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_json_safe(metrics), indent=2, allow_nan=False))
    os.replace(tmp, metrics_path)


def _json_safe(obj):
    """Recursively convert NaN/Inf and numpy scalars so metrics.json is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def load_metrics(path: Path | None = None) -> dict:
    """Read metrics.json, raising a clear error if it is missing or corrupt."""
    path = Path(path or METRICS_OUT)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the pipeline first.")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is corrupt ({exc}); re-run the pipeline.") from exc


def main(in_path: Path = DEFAULT_IN) -> tuple[pd.DataFrame, dict]:
    if not Path(in_path).exists():
        raise FileNotFoundError(f"{in_path} not found - run `python -m src.rules` first.")
    scored, metrics = score_transactions(pd.read_parquet(in_path))
    save_outputs(scored, metrics)
    for row in metrics["comparison"]:
        if row["precision"] is None:
            print(f"{row['approach']:<18} flagged={row['flagged']:,} (no ground-truth labels)")
        else:
            print(f"{row['approach']:<18} P={row['precision']:.3f} R={row['recall']:.3f} "
                  f"F1={row['f1']:.3f} flagged={row['flagged']:,}")
    return scored, metrics


if __name__ == "__main__":
    main()
