"""
In-memory scoring of small PaySim-shaped batches with the saved model bundle.

Used by the REST API (`POST /score`) and the console's "Bring your data" page for
files small enough to score without the full medallion pipeline. Features are built
by the same `silver_sql` statement the batch pipeline uses, so there is no
training/serving skew. Recipient-history features only see the rows in the batch;
score large files with `python -m src.paysim --mode score` instead.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.paysim.ingest import OPTIONAL_INT, REQUIRED
from src.paysim.models import MobileTriageConfig, ModelBundle, score_frame
from src.paysim.transform import MobileRuleConfig, silver_sql

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "data" / "paysim" / "models"
MAX_BATCH_ROWS = 250_000

RESPONSE_COLUMNS = ["txn_id", "step", "timestamp", "account_id", "counterparty_id", "merchant_category", "amount",
                    "rule_account_drain", "rule_dest_not_credited", "rule_large_transfer", "rule_mule_fan_in",
                    "rules_triggered", "ml_fraud_prob", "ml_fraud_score", "ml_behaviour_score", "ml_anomaly_score",
                    "ml_flag", "gb_flag", "rule_severity", "triage_score", "risk_tier", "priority_flag",
                    "is_exception", "audit_reason"]


@lru_cache(maxsize=4)
def _bundle(path: str, mtime: float) -> ModelBundle:
    return ModelBundle.load(Path(path))


def load_bundle(models_dir: Path | str = DEFAULT_MODELS) -> ModelBundle:
    """Cached by path and modification time, so a retrain is picked up automatically."""
    meta = Path(models_dir) / "model_meta.json"
    if not meta.exists():
        raise FileNotFoundError(f"No trained models in {models_dir} - run `python -m src.paysim` first.")
    return _bundle(str(Path(models_dir).resolve()), meta.stat().st_mtime)


def validate_batch(raw: pd.DataFrame) -> pd.DataFrame:
    """Check and coerce a PaySim-shaped frame; raises ValueError with a readable message."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    if len(raw) == 0:
        raise ValueError("The batch is empty.")
    if len(raw) > MAX_BATCH_ROWS:
        raise ValueError(f"At most {MAX_BATCH_ROWS:,} rows can be scored in memory; "
                         "use `python -m src.paysim --mode score` for larger files.")
    df = raw.copy()
    for c in ("step",):
        df[c] = pd.to_numeric(df[c], errors="raise").astype("int32")
    for c in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
        if (df[c] < 0).any():
            raise ValueError(f"`{c}` contains negative values.")
    df["type"] = df["type"].astype(str).str.upper().str.strip()
    bad = sorted(set(df["type"]) - {"PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"})
    if bad:
        raise ValueError(f"Unknown transaction type(s): {', '.join(bad[:5])}")
    for c in ("nameOrig", "nameDest"):
        df[c] = df[c].astype(str)
    for c, default in OPTIONAL_INT.items():
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(default).astype("int8") if c in df else np.int8(default)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


def score_batch(raw: pd.DataFrame, models_dir: Path | str = DEFAULT_MODELS,
                rules: MobileRuleConfig = MobileRuleConfig(),
                cfg: MobileTriageConfig = MobileTriageConfig()) -> pd.DataFrame:
    """Validate, featurise (same SQL as the pipeline) and score a PaySim-shaped batch."""
    bundle = load_bundle(models_dir)
    batch = validate_batch(raw)
    with duckdb.connect(database=":memory:") as con:
        con.register("batch", batch)
        silver = con.execute(f"SELECT * FROM ({silver_sql('batch', rules, score_only=True)}) ORDER BY row_id").df()
    return score_frame(silver, bundle, cfg, rules)
