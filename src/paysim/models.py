"""
Models, severity, triage and audit rationale for the mobile-money pack.

* Gradient boosting (supervised) - trained on the *train* window only, with a
  deterministic 10% negative sample and an exact prior correction back to the true
  fraud rate. Two variants: `full` (all features) and `behaviour` (no balance fields),
  the latter quantifying how much signal PaySim's balance columns leak.
* Isolation Forest (unsupervised) - its 0-100 scaler and flag threshold are frozen on
  training data, so scores on later data are genuinely out-of-sample.
* Triage - the same transparent blend as the retail pack: when a control fires,
  `w x rule severity + (1 - w) x model score`; otherwise a discounted model score.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

from src.paysim.transform import BEHAVIOUR_FEATURES, FULL_FEATURES, MobileRuleConfig

TIERS = ["Critical", "High", "Medium", "Low"]
MODEL_VERSION = "1.0.0"


@dataclass(frozen=True)
class MobileTriageConfig:
    rule_weight: float = 0.60
    ml_only_weight: float = 0.90
    critical_threshold: float = 85.0
    high_threshold: float = 65.0
    medium_threshold: float = 40.0
    minutes_per_case: int = 5
    if_contamination: float = 0.01        # share of training rows the IF flags
    negative_sample_rate: float = 0.10    # negatives kept for supervised training
    if_train_rows: int = 250_000
    n_estimators_if: int = 100
    hgb_max_iter: int = 400
    random_state: int = 42

    def __post_init__(self) -> None:
        checks = {
            "rule_weight in [0, 1]": 0 <= self.rule_weight <= 1,
            "ml_only_weight in [0, 1]": 0 <= self.ml_only_weight <= 1,
            "0 <= medium <= high <= critical <= 100":
                0 <= self.medium_threshold <= self.high_threshold <= self.critical_threshold <= 100,
            "if_contamination in (0, 0.5]": 0 < self.if_contamination <= 0.5,
            "negative_sample_rate in (0, 1]": 0 < self.negative_sample_rate <= 1,
            "minutes_per_case >= 0": self.minutes_per_case >= 0,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"Invalid MobileTriageConfig: {bad}")


# --------------------------------------------------------------------------- #
# Model bundle
# --------------------------------------------------------------------------- #
@dataclass
class ModelBundle:
    hgb_full: HistGradientBoostingClassifier
    hgb_behaviour: HistGradientBoostingClassifier
    iforest: IsolationForest
    if_low: float
    if_high: float
    if_threshold: float
    gb_threshold: float              # on the 0-100 fraud score, chosen on the validation window
    negative_sample_rate: float
    meta: dict = field(default_factory=dict)

    # -- scoring -----------------------------------------------------------
    def _proba(self, model, X: np.ndarray) -> np.ndarray:
        p_s = np.clip(model.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
        odds = p_s / (1 - p_s) * self.negative_sample_rate   # undo negative down-sampling
        return odds / (1 + odds)

    def fraud_probability(self, frame: pd.DataFrame) -> np.ndarray:
        return self._proba(self.hgb_full, frame[FULL_FEATURES].to_numpy(np.float32))

    def behaviour_probability(self, frame: pd.DataFrame) -> np.ndarray:
        return self._proba(self.hgb_behaviour, frame[BEHAVIOUR_FEATURES].to_numpy(np.float32))

    def if_raw(self, frame: pd.DataFrame) -> np.ndarray:
        return -self.iforest.score_samples(frame[FULL_FEATURES].to_numpy(np.float32))

    def if_score(self, raw: np.ndarray) -> np.ndarray:
        span = max(self.if_high - self.if_low, 1e-12)
        return np.clip((raw - self.if_low) / span * 100.0, 0, 100)

    # -- persistence -------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.hgb_full, directory / "hgb_full.joblib")
        joblib.dump(self.hgb_behaviour, directory / "hgb_behaviour.joblib")
        joblib.dump(self.iforest, directory / "iforest.joblib")
        meta = {**self.meta, "if_low": self.if_low, "if_high": self.if_high, "if_threshold": self.if_threshold,
                "gb_threshold": self.gb_threshold, "negative_sample_rate": self.negative_sample_rate,
                "full_features": FULL_FEATURES, "behaviour_features": BEHAVIOUR_FEATURES,
                "model_version": MODEL_VERSION}
        (directory / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> ModelBundle:
        directory = Path(directory)
        meta_path = directory / "model_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No trained models in {directory} - run the PaySim pipeline first.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("full_features") != FULL_FEATURES:
            raise ValueError("Saved models were trained on a different feature set - retrain them.")
        return cls(
            hgb_full=joblib.load(directory / "hgb_full.joblib"),
            hgb_behaviour=joblib.load(directory / "hgb_behaviour.joblib"),
            iforest=joblib.load(directory / "iforest.joblib"),
            if_low=meta["if_low"], if_high=meta["if_high"], if_threshold=meta["if_threshold"],
            gb_threshold=meta["gb_threshold"], negative_sample_rate=meta["negative_sample_rate"], meta=meta,
        )


def _hgb(cfg: MobileTriageConfig) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=cfg.hgb_max_iter, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
        random_state=cfg.random_state)


def train_models(train: pd.DataFrame, valid: pd.DataFrame, cfg: MobileTriageConfig) -> ModelBundle:
    """Fit on the (down-sampled) train window; choose the operating threshold on validation."""
    from src.evaluation import best_f1_threshold

    y = train["ground_truth_anomaly"].to_numpy(int)
    if y.sum() < 2 or (y == 0).sum() < 2:
        raise ValueError("The training window needs both fraud and legitimate transactions.")
    hgb_full = _hgb(cfg).fit(train[FULL_FEATURES].to_numpy(np.float32), y)
    hgb_beh = _hgb(cfg).fit(train[BEHAVIOUR_FEATURES].to_numpy(np.float32), y)

    rng = np.random.default_rng(cfg.random_state)
    sample = train if len(train) <= cfg.if_train_rows else train.iloc[
        np.sort(rng.choice(len(train), cfg.if_train_rows, replace=False))]
    iforest = IsolationForest(n_estimators=cfg.n_estimators_if, max_samples=min(512, len(sample)),
                              contamination="auto", random_state=cfg.random_state, n_jobs=-1)
    X_if = sample[FULL_FEATURES].to_numpy(np.float32)
    iforest.fit(X_if)
    raw = -iforest.score_samples(X_if)
    lo, hi = float(np.percentile(raw, 0.5)), float(np.percentile(raw, 99.9))

    bundle = ModelBundle(hgb_full, hgb_beh, iforest, if_low=lo, if_high=hi,
                         if_threshold=float(np.percentile(raw, 100 * (1 - cfg.if_contamination))),
                         gb_threshold=50.0, negative_sample_rate=cfg.negative_sample_rate)
    behaviour_threshold = 50.0
    if len(valid) and valid["ground_truth_anomaly"].sum() > 0:
        v_score = bundle.fraud_probability(valid) * 100
        bundle.gb_threshold = float(np.clip(best_f1_threshold(valid["ground_truth_anomaly"], v_score), 0.01, 99.99))
        b_score = bundle.behaviour_probability(valid) * 100
        behaviour_threshold = float(np.clip(best_f1_threshold(valid["ground_truth_anomaly"], b_score), 0.01, 99.99))
    bundle.meta = {
        "train_rows_sampled": len(train), "train_frauds": int(y.sum()),
        "hgb_iterations_full": int(hgb_full.n_iter_), "hgb_iterations_behaviour": int(hgb_beh.n_iter_),
        "behaviour_threshold": behaviour_threshold, "config": asdict(cfg),
    }
    return bundle


# --------------------------------------------------------------------------- #
# Severity, triage, rationale (vectorised)
# --------------------------------------------------------------------------- #
def rule_severity(frame: pd.DataFrame, rules: MobileRuleConfig = MobileRuleConfig()) -> np.ndarray:
    """0-100 severity of the strongest control breach (+8 per additional control)."""
    amount = frame["amount"].to_numpy(float)
    fanin = frame["dest_fanin_24h"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        large = np.clip(35 + 10 * np.log2(np.maximum(amount, 1) / rules.large_transfer_threshold), 35, 70)
    mule = np.clip(40 + 5 * (fanin - rules.fan_in_min), 40, 70)
    parts = np.vstack([
        92 * frame["rule_account_drain"].to_numpy(float),
        75 * frame["rule_dest_not_credited"].to_numpy(float),
        large * frame["rule_large_transfer"].to_numpy(float),
        mule * frame["rule_mule_fan_in"].to_numpy(float),
    ])
    count = frame["rule_count"].to_numpy(float)
    return np.clip(parts.max(axis=0) + 8 * np.clip(count - 1, 0, None), 0, 100)


def triage(severity: np.ndarray, rule_flag: np.ndarray, model_score: np.ndarray,
           cfg: MobileTriageConfig) -> tuple[np.ndarray, np.ndarray]:
    blended = cfg.rule_weight * severity + (1 - cfg.rule_weight) * model_score
    score = np.clip(np.where(rule_flag == 1, blended, cfg.ml_only_weight * model_score), 0, 100).round(1)
    tier = np.select([score >= cfg.critical_threshold, score >= cfg.high_threshold,
                      score >= cfg.medium_threshold], ["Critical", "High", "Medium"], default="Low")
    return score, tier


ACTIONS = {
    "Critical": "Freeze outgoing payments and pass to the fraud team within the hour; consider reporting it to "
                "the authorities.",
    "High": "Review first; confirm with the sender before the money is released.",
    "Medium": "Review in the normal list; close it if it fits the customer's usual behaviour.",
    "Low": "No action needed; kept for spot checks.",
}
TYPE_WORDS = {"TRANSFER": "transfer", "CASH_OUT": "cash withdrawal", "PAYMENT": "payment", "CASH_IN": "deposit",
              "DEBIT": "debit"}


def audit_reasons(frame: pd.DataFrame, rules: MobileRuleConfig = MobileRuleConfig()) -> pd.Series:
    """Plain-English reason for every flagged transaction; empty string for the rest."""
    n = len(frame)
    out = np.full(n, "", dtype=object)
    exc = frame["is_exception"].to_numpy(bool)
    if not exc.any():
        return pd.Series(out, index=frame.index)
    f = frame.loc[exc]
    money = f["amount"].map("${:,.2f}".format)
    typ = f["merchant_category"].astype(str).map(lambda t: TYPE_WORDS.get(t, t.lower()))
    parts = [
        np.where(f["rule_account_drain"] == 1,
                 "Account emptied: the sender's whole " + f["oldbalanceOrg"].map("${:,.2f}".format)
                 + " balance left in one " + typ, ""),
        np.where(f["rule_dest_not_credited"] == 1,
                 "Money never arrived: receiver " + f["counterparty_id"].astype(str) + " never received the "
                 + money, ""),
        np.where(f["rule_large_transfer"] == 1,
                 "Large transfer: " + money + " is over the $"
                 + f"{rules.large_transfer_threshold:,.0f}" + " limit", ""),
        np.where(f["rule_mule_fan_in"] == 1,
                 "Possible money mule: the receiver got " + f["dest_fanin_24h"].astype(int).astype(str)
                 + " transfers or withdrawals within 24 hours", ""),
        np.where(f["ml_fraud_score"] >= 50,
                 "AI fraud score " + f["ml_fraud_score"].round().astype(int).astype(str) + "/100", ""),
        np.where((f["rule_flag"] == 0) & (f["ml_flag"] == 1),
                 "Unusual activity (" + f["ml_anomaly_score"].round().astype(int).astype(str) + "/100)", ""),
    ]
    joined = pd.Series("", index=f.index, dtype=object)
    for part in parts:  # vectorised "; ".join over non-empty parts
        part = pd.Series(part, index=f.index, dtype=object)
        sep = np.where((joined != "") & (part != ""), "; ", "")
        joined = joined + sep + part
    tier = f["risk_tier"].astype(str)
    head = tier.str.upper() + " risk (score " + f["triage_score"].round().astype(int).astype(str) + "/100). "
    body = joined.where(joined != "", "The AI model sees risk even though no rule was broken")
    out[exc] = (head + body + ". Next step: " + tier.map(ACTIONS)).to_numpy()
    return pd.Series(out, index=frame.index)


def score_frame(frame: pd.DataFrame, bundle: ModelBundle, cfg: MobileTriageConfig,
                rules: MobileRuleConfig = MobileRuleConfig()) -> pd.DataFrame:
    """Attach model scores, severity, triage, tiers, flags and rationale to silver rows."""
    out = frame.copy()
    p_full = bundle.fraud_probability(out)
    out["ml_fraud_prob"] = p_full.astype(np.float32)
    out["ml_fraud_score"] = (p_full * 100).round(2).astype(np.float32)
    out["ml_behaviour_score"] = (bundle.behaviour_probability(out) * 100).round(2).astype(np.float32)
    raw = bundle.if_raw(out)
    out["ml_raw_score"] = raw.astype(np.float32)
    out["ml_anomaly_score"] = bundle.if_score(raw).round(2).astype(np.float32)
    out["ml_flag"] = (raw > bundle.if_threshold).astype(np.int8)
    out["gb_flag"] = (out["ml_fraud_score"] >= bundle.gb_threshold).astype(np.int8)
    out["rule_severity"] = rule_severity(out, rules).round(1).astype(np.float32)
    score, tier = triage(out["rule_severity"].to_numpy(), out["rule_flag"].to_numpy(),
                         out["ml_fraud_score"].to_numpy(float), cfg)
    out["triage_score"] = score.astype(np.float32)
    out["risk_tier"] = tier
    out["priority_flag"] = np.isin(tier, ["Critical", "High"]).astype(np.int8)
    out["is_exception"] = ((out["rule_flag"] == 1) | (out["ml_flag"] == 1) | (out["gb_flag"] == 1)
                           | (out["risk_tier"] != "Low")).astype(np.int8)
    out["audit_reason"] = audit_reasons(out, rules)
    out["anomaly_type"] = np.where(out["ground_truth_anomaly"] == 1,
                                   "fraud_" + out["merchant_category"].str.lower(), "none")
    return out
