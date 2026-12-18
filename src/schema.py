"""
Transaction schema validation and normalisation.

Every dataset entering the engine (the synthetic generator, a Parquet file on disk,
or a user-uploaded CSV) passes through `validate_transactions`, which guarantees
the invariants the SQL controls and the model rely on:

* required columns present (after optional column mapping / synonym matching)
* `timestamp` is a timezone-naive datetime (strings and tz-aware values converted)
* `amount` is numeric, finite and non-negative (credits are scored by magnitude)
* `txn_id` exists and is unique (generated or de-duplicated if necessary)
* optional descriptive columns filled with explicit defaults
* `is_foreign` derived from each account's home (modal) country when absent
* engine output columns stripped so re-scoring a scored file cannot collide
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["account_id", "timestamp", "amount"]
OPTIONAL_DEFAULTS: dict[str, object] = {
    "txn_id": None,                # generated when absent
    "merchant_category": "Unknown",
    "country": "UNK",
    "channel": "Unknown",
    "is_foreign": None,            # derived when absent
}
LABEL_COLUMNS = ["ground_truth_anomaly", "anomaly_type"]
CANONICAL_COLUMNS = ["txn_id", *REQUIRED_COLUMNS, "merchant_category", "country", "channel",
                     "is_foreign"]

# Columns produced by the engine itself; dropped from inputs to avoid name collisions.
ENGINE_OUTPUT_PREFIXES = ("rule_", "ml_", "triage_", "risk_", "priority_", "is_exception",
                          "audit_", "txns_", "prior_", "near_ctr_", "velocity_", "account_")

MIN_ROWS = 2

# Synonyms used to auto-map arbitrary upload headers onto the canonical schema.
COLUMN_SYNONYMS: dict[str, list[str]] = {
    "txn_id": ["txn_id", "transaction_id", "trans_id", "txnid", "id", "reference", "ref", "trans_num",
               "transaction_number", "transaction_ref"],
    "account_id": ["account_id", "account", "acct", "acct_id", "customer_id", "client_id", "card_id",
                   "account_number", "account_no", "acct_no", "customer_no", "customer_number", "customer",
                   "client", "cc_num", "card_number", "user_id", "nameorig", "src_account", "sender",
                   "payer", "originator"],
    "timestamp": ["timestamp", "datetime", "date_time", "transaction_date", "txn_date", "transaction_time",
                  "trans_date_trans_time", "posted_at", "posting_date", "booking_date", "created_at",
                  "event_time", "date", "time"],
    "amount": ["amount", "amt", "transaction_amount", "txn_amount", "trans_amount", "amount_usd",
               "amount_gbp", "amount_eur", "value"],
    "merchant_category": ["merchant_category", "category", "mcc", "merchant_type",
                          "merchant", "type"],
    "country": ["country", "country_code", "merchant_country", "location_country"],
    "channel": ["channel", "payment_channel", "txn_channel", "method", "entry_mode"],
    "is_foreign": ["is_foreign", "foreign", "cross_border", "international"],
    "ground_truth_anomaly": ["ground_truth_anomaly", "is_fraud", "fraud", "label",
                             "is_anomaly", "anomaly", "isfraud", "class"],
    "anomaly_type": ["anomaly_type", "fraud_type", "label_type"],
}


class SchemaError(ValueError):
    """Raised when a dataset cannot be coerced into the engine's schema."""


@dataclass
class ValidationResult:
    df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    has_labels: bool = False
    dropped_rows: int = 0


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Best-effort map of canonical field -> source column using header synonyms."""
    normalised = {_norm(c): c for c in columns}
    used: set[str] = set()
    mapping: dict[str, str | None] = {}
    for target, synonyms in COLUMN_SYNONYMS.items():
        mapping[target] = None
        for syn in synonyms:
            src = normalised.get(syn)
            if src is not None and src not in used:
                mapping[target] = src
                used.add(src)
                break
    return mapping


def _to_binary(series: pd.Series, name: str) -> pd.Series:
    """Coerce booleans / 'yes' / 'true' / 1 / 0 into int8 0/1."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("int8")
    text = series.astype(str).str.strip().str.lower()
    truthy = text.isin({"1", "1.0", "true", "t", "yes", "y", "fraud", "anomaly"})
    falsy = text.isin({"0", "0.0", "false", "f", "no", "n", "normal", "legit", "none", "nan", ""})
    if not (truthy | falsy).all():
        bad = series[~(truthy | falsy)].astype(str).unique()[:3]
        raise SchemaError(f"Column '{name}' must be binary (0/1, true/false); found {list(bad)}.")
    return truthy.astype("int8")


def _parse_timestamps(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        ts = series
    elif pd.api.types.is_numeric_dtype(series):
        # Numeric epochs: pick the unit by magnitude (s / ms / us / ns).
        mag = series.abs().median()
        unit = "s" if mag < 1e11 else "ms" if mag < 1e14 else "us" if mag < 1e17 else "ns"
        ts = pd.to_datetime(series, unit=unit, errors="coerce")
    else:
        # utc=True lets naive and offset-bearing strings ("...Z", "+05:00") coexist;
        # naive values are read as UTC so their wall-clock time is preserved below.
        ts = pd.to_datetime(series.astype("string"), errors="coerce", format="mixed", utc=True)
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts.astype("datetime64[us]")


def validate_transactions(raw: pd.DataFrame,
                          mapping: dict[str, str | None] | None = None,
                          auto_map: bool = True) -> ValidationResult:
    """Validate and normalise a transaction table; never mutates the input."""
    if raw is None or not isinstance(raw, pd.DataFrame):
        raise SchemaError("Expected a pandas DataFrame of transactions.")
    if raw.empty:
        raise SchemaError("The dataset is empty.")

    warnings: list[str] = []
    df = raw.copy()

    # 1. Column mapping: explicit mapping wins, then exact names, then synonyms.
    resolved = suggest_column_mapping(list(df.columns)) if auto_map else {}
    resolved = {k: v for k, v in resolved.items() if v is not None}
    for target, src in (mapping or {}).items():
        if src:
            resolved[target] = src
    for target in list(COLUMN_SYNONYMS):
        if target in df.columns:
            resolved.setdefault(target, target)
    missing_src = [src for src in resolved.values() if src not in df.columns]
    if missing_src:
        raise SchemaError(f"Mapped column(s) not found in data: {missing_src}.")

    out = pd.DataFrame(index=df.index)
    for target, src in resolved.items():
        out[target] = df[src]
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise SchemaError(
            f"Missing required column(s): {missing}. Map them explicitly; available columns: "
            f"{list(map(str, df.columns))[:20]}"
        )
    dropped_engine = [c for c in df.columns if str(c).startswith(ENGINE_OUTPUT_PREFIXES)
                      and c not in resolved.values()]
    if dropped_engine:
        warnings.append(f"Ignored {len(dropped_engine)} engine output column(s) from a previous run.")

    # 2. Core types.
    out["account_id"] = out["account_id"].astype("string").str.strip()
    out["timestamp"] = _parse_timestamps(out["timestamp"])
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").astype("float64")
    out.loc[~np.isfinite(out["amount"].to_numpy(dtype=float, na_value=np.nan)), "amount"] = np.nan

    bad = out["account_id"].isna() | out["account_id"].eq("") | out["timestamp"].isna() \
        | out["amount"].isna()
    n_bad = int(bad.sum())
    if n_bad:
        warnings.append(f"Dropped {n_bad:,} row(s) with a missing/invalid account, timestamp or amount.")
        out = out[~bad]
    if len(out) < MIN_ROWS:
        raise SchemaError(f"At least {MIN_ROWS} valid transactions are required "
                          f"(found {len(out)} after cleaning).")

    negative = out["amount"] < 0
    if negative.any():
        warnings.append(f"{int(negative.sum()):,} negative amount(s) (credits/refunds) scored by magnitude.")
        out.loc[negative, "amount"] = out.loc[negative, "amount"].abs()

    # 3. Transaction identifiers.
    if "txn_id" not in out.columns or out["txn_id"].isna().all():
        out["txn_id"] = [f"TXN{i:07d}" for i in range(1, len(out) + 1)]
        warnings.append("No transaction ID column found; generated sequential txn_id values.")
    out["txn_id"] = out["txn_id"].astype("string").fillna("MISSING")
    dup = out["txn_id"].duplicated(keep=False)
    if dup.any():
        suffix = out.groupby("txn_id").cumcount().astype(str)
        out.loc[dup, "txn_id"] = out.loc[dup, "txn_id"] + "-" + suffix[dup]
        warnings.append(f"Made {int(dup.sum()):,} duplicate txn_id value(s) unique.")

    # 4. Optional descriptive columns.
    for col, default in OPTIONAL_DEFAULTS.items():
        if col in ("txn_id", "is_foreign"):
            continue
        if col not in out.columns:
            out[col] = default
        out[col] = out[col].astype("string").fillna(str(default)).str.strip()
    out["country"] = out["country"].str.upper()

    if "is_foreign" in out.columns:
        out["is_foreign"] = _to_binary(out["is_foreign"], "is_foreign")
    else:
        home = (out.groupby("account_id")["country"]
                .agg(lambda s: s.value_counts().idxmax()))
        out["is_foreign"] = (out["country"] != out["account_id"].map(home)).astype("int8")
        if (out["country"] != "UNK").any():
            warnings.append("Derived is_foreign from each account's most frequent (home) country.")

    # 5. Optional ground-truth labels (only used for benchmarking).
    has_labels = "ground_truth_anomaly" in out.columns
    if has_labels:
        out["ground_truth_anomaly"] = _to_binary(out["ground_truth_anomaly"], "ground_truth_anomaly")
        if "anomaly_type" not in out.columns:
            out["anomaly_type"] = np.where(out["ground_truth_anomaly"] == 1, "labelled", "none")
        out["anomaly_type"] = out["anomaly_type"].astype("string").fillna("none")
        out.loc[out["ground_truth_anomaly"] == 0, "anomaly_type"] = "none"
    elif "anomaly_type" in out.columns:
        out = out.drop(columns="anomaly_type")

    cols = CANONICAL_COLUMNS + (LABEL_COLUMNS if has_labels else [])
    out = (out[cols].sort_values(["timestamp", "account_id", "txn_id"], kind="mergesort")
           .reset_index(drop=True))
    for col in ["txn_id", "account_id", "merchant_category", "country", "channel"]:
        out[col] = out[col].astype(str)
    if has_labels:
        out["anomaly_type"] = out["anomaly_type"].astype(str)
    return ValidationResult(df=out, warnings=warnings, has_labels=has_labels, dropped_rows=n_bad)


MAX_UPLOAD_ROWS = 1_000_000


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded CSV / TSV / Parquet file into a DataFrame (no validation yet)."""
    import io

    name = (filename or "").lower()
    if not data:
        raise SchemaError("The uploaded file is empty.")
    try:
        if name.endswith((".parquet", ".pq")):
            df = pd.read_parquet(io.BytesIO(data))
        elif name.endswith((".csv", ".txt", ".tsv")):
            df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", nrows=MAX_UPLOAD_ROWS + 1)
        else:
            raise SchemaError("Unsupported file type: upload a .csv, .tsv or .parquet file.")
    except SchemaError:
        raise
    except Exception as exc:  # parser errors become friendly validation errors
        raise SchemaError(f"Could not parse '{filename}': {exc}") from exc
    if len(df) > MAX_UPLOAD_ROWS:
        raise SchemaError(f"File has more than {MAX_UPLOAD_ROWS:,} rows; please sample it first.")
    if df.empty or len(df.columns) == 0:
        raise SchemaError("The uploaded file contains no rows.")
    return df


def has_ground_truth(df: pd.DataFrame) -> bool:
    return "ground_truth_anomaly" in df.columns and df["ground_truth_anomaly"].notna().all()
