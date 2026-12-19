"""
PaySim / mobile-money pipeline orchestrator.

    python -m src.paysim --source dataset/Synthetic_Financial_Datasets_For_Fraud_Detection.csv

Stages (each timed and recorded in `manifest.json` for lineage):

    fingerprint -> bronze (typed Parquet) -> contract (data quality) -> silver (features + controls)
    -> train (time-split, train window only) -> score (chunked) -> gold (app working set,
    hourly aggregates, what-if slice) -> evaluate (out-of-time test window) -> model card

Two modes:
    train  learn models from the labelled source and evaluate them out-of-time (default)
    score  score a new file with previously trained models (labels optional)

Re-runs are incremental: when the source fingerprint and configuration are unchanged
and the outputs exist, the run returns the cached manifest immediately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import evaluation as E
from src import quality
from src.paysim import ingest
from src.paysim.models import MobileTriageConfig, ModelBundle, score_frame, train_models
from src.paysim.transform import (
    BEHAVIOUR_FEATURES,
    FULL_FEATURES,
    RULE_COLUMNS,
    RULE_LABELS,
    MobileRuleConfig,
    silver_sql,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "dataset" / "Synthetic_Financial_Datasets_For_Fraud_Detection.csv"
DEFAULT_OUT = ROOT / "data" / "paysim"
PAYSIM_HEADER = {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
                 "oldbalanceDest", "newbalanceDest"}
PIPELINE_VERSION = "2.0.0"
APP_MEDIUM_CAP, APP_LOW_EXC_SAMPLE, APP_BACKGROUND_SAMPLE = 40_000, 25_000, 20_000


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def bronze(self) -> Path: return self.root / "bronze" / "transactions.parquet"
    @property
    def silver(self) -> Path: return self.root / "silver" / "transactions.parquet"
    @property
    def scored(self) -> Path: return self.root / "gold" / "scored.parquet"
    @property
    def app_frame(self) -> Path: return self.root / "gold" / "app_frame.parquet"
    @property
    def hourly(self) -> Path: return self.root / "gold" / "hourly.parquet"
    @property
    def whatif(self) -> Path: return self.root / "gold" / "whatif.parquet"
    @property
    def metrics(self) -> Path: return self.root / "metrics.json"
    @property
    def quality(self) -> Path: return self.root / "quality.json"
    @property
    def manifest(self) -> Path: return self.root / "manifest.json"
    @property
    def models(self) -> Path: return self.root / "models"
    @property
    def tmp(self) -> Path: return self.root / "tmp"


def _connect(paths: Paths, memory_limit: str = "1500MB") -> duckdb.DuckDBPyConnection:
    paths.tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{paths.tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _pq(path: Path) -> str:
    return f"read_parquet('{Path(path).as_posix()}')"


def _copy(con, sql: str, out: Path, order_by: str | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.parquet")
    order = f" ORDER BY {order_by}" if order_by else ""
    con.execute(f"COPY (SELECT * FROM ({sql}){order}) TO '{tmp.as_posix()}' "
                "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)")
    os.replace(tmp, out)


def _config_hash(*objs) -> str:
    payload = json.dumps([asdict(o) for o in objs], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _versions() -> dict:
    import sklearn

    return {"python": platform.python_version(), "duckdb": duckdb.__version__, "pandas": pd.__version__,
            "pyarrow": pa.__version__, "scikit-learn": sklearn.__version__, "pipeline": PIPELINE_VERSION}


class _Stages:
    """Collects per-stage timings and row counts for the lineage manifest."""

    def __init__(self, log: Callable[[str], None]):
        self.items: list[dict] = []
        self.log = log

    def run(self, name: str, fn, output: Path | None = None, detail: str = ""):
        self.log(f"[{len(self.items) + 1}] {name}{' - ' + detail if detail else ''}")
        t0 = time.perf_counter()
        result = fn()
        rec = {"stage": name, "seconds": round(time.perf_counter() - t0, 2)}
        if isinstance(result, dict) and "rows" in result:
            rec["rows"] = int(result["rows"])
        if output is not None and Path(output).exists():
            rec["output"] = Path(output).as_posix()
            rec["bytes"] = Path(output).stat().st_size
        self.items.append(rec)
        self.log(f"    done in {rec['seconds']}s" + (f" | {rec['rows']:,} rows" if "rows" in rec else ""))
        return result


# --------------------------------------------------------------------------- #
# Stage implementations
# --------------------------------------------------------------------------- #
def _contract(con, paths: Paths) -> dict:
    rel = f"(SELECT *, COUNT(*) OVER (PARTITION BY row_id) AS rid_dupes FROM {_pq(paths.bronze)})"
    report = quality.run_contract(con, rel, "paysim_raw", quality.PAYSIM_RAW, raise_on_error=True)
    paths.quality.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_window(con, paths: Paths, where: str, columns: list[str]) -> pd.DataFrame:
    cols = ", ".join(dict.fromkeys(columns))
    return con.execute(f"SELECT {cols} FROM {_pq(paths.silver)} WHERE {where}").df()


def _train(con, paths: Paths, cfg: MobileTriageConfig) -> ModelBundle:
    cols = [*FULL_FEATURES, "ground_truth_anomaly"]
    keep = round(cfg.negative_sample_rate * 1000)
    train = _load_window(con, paths, f"split = 'train' AND (ground_truth_anomaly = 1 OR "
                                     f"(row_id * 2654435761) % 1000 < {keep})", cols)
    valid = _load_window(con, paths, "split = 'valid'", cols)
    bundle = train_models(train, valid, cfg)
    bundle.save(paths.models)
    return bundle


def _score(paths: Paths, bundle: ModelBundle, cfg: MobileTriageConfig, rules: MobileRuleConfig,
           batch_rows: int = 400_000) -> dict:
    pf = pq.ParquetFile(paths.silver)
    tmp = paths.scored.with_suffix(".tmp.parquet")
    paths.scored.parent.mkdir(parents=True, exist_ok=True)
    writer, schema, rows = None, None, 0
    try:
        for batch in pf.iter_batches(batch_size=batch_rows):
            frame = score_frame(batch.to_pandas(), bundle, cfg, rules)
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            writer.write_table(table.cast(schema), row_group_size=250_000)
            rows += len(frame)
    finally:
        if writer is not None:
            writer.close()
    os.replace(tmp, paths.scored)
    return {"rows": rows}


def _gold(con, paths: Paths) -> dict:
    s = _pq(paths.scored)
    app_sql = f"""
        SELECT * FROM {s} WHERE risk_tier IN ('Critical', 'High')
        UNION
        (SELECT * FROM {s} WHERE risk_tier = 'Medium' ORDER BY triage_score DESC, row_id LIMIT {APP_MEDIUM_CAP})
        UNION
        (SELECT * FROM {s} WHERE risk_tier = 'Low' AND is_exception = 1
         USING SAMPLE reservoir({APP_LOW_EXC_SAMPLE} ROWS) REPEATABLE (42))
        UNION
        (SELECT * FROM {s} WHERE is_exception = 0 USING SAMPLE reservoir({APP_BACKGROUND_SAMPLE} ROWS) REPEATABLE (42))
        UNION
        SELECT * FROM {s} WHERE ground_truth_anomaly = 1"""
    _copy(con, app_sql, paths.app_frame, order_by="row_id")
    _copy(con, f"""
        SELECT date_trunc('hour', timestamp) AS period, risk_tier,
               COUNT(*) AS transactions, SUM(is_exception) AS exceptions,
               SUM(ground_truth_anomaly) AS frauds, SUM(rule_account_drain) AS headline,
               SUM(amount) AS amount
        FROM {s} GROUP BY 1, 2""", paths.hourly, order_by="period, risk_tier")
    _copy(con, f"""
        SELECT txn_id, amount, merchant_category, dest_fanin_24h, rule_account_drain, rule_dest_not_credited,
               rule_large_transfer, rule_mule_fan_in, rule_count, rule_flag, rule_severity, ml_fraud_score,
               ml_raw_score, ml_flag, gb_flag, incumbent_flag, ground_truth_anomaly, triage_score, risk_tier
        FROM {s} WHERE split = 'test'""", paths.whatif, order_by="txn_id")
    n = con.execute(f"SELECT COUNT(*) FROM {_pq(paths.app_frame)}").fetchone()[0]
    return {"rows": n}


APPROACHES = [("Existing bank flag", "incumbent_flag"), ("Fixed rules", "rule_flag"),
              ("Unusual-activity detector", "ml_flag"), ("AI model (no balance data)", "behaviour_flag"),
              ("AI fraud model", "gb_flag"), ("Combined score", "priority_flag")]


def _dataset_facts(con, paths: Paths, name: str) -> dict:
    s = _pq(paths.scored)
    row = con.execute(f"""SELECT COUNT(*), COUNT(DISTINCT account_id), COUNT(DISTINCT counterparty_id),
                                 SUM(ground_truth_anomaly), MIN(timestamp), MAX(timestamp),
                                 SUM(amount * ground_truth_anomaly), SUM(amount)
                          FROM {s}""").fetchone()
    n, payers, recips, frauds, start, end, fraud_value, value = row
    return {"name": name, "transactions": int(n), "accounts": int(payers), "counterparties": int(recips),
            "ground_truth_anomalies": int(frauds or 0), "anomaly_rate": round(float(frauds or 0) / max(n, 1), 6),
            "fraud_value": round(float(fraud_value or 0), 2), "total_value": round(float(value or 0), 2),
            "start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date())}


def _risk_tiers(con, paths: Paths, has_labels: bool) -> dict:
    s = _pq(paths.scored)
    rows = con.execute(f"SELECT risk_tier, COUNT(*), AVG(ground_truth_anomaly) FROM {s} GROUP BY 1").fetchall()
    found = {t: (int(c), (round(float(r), 4) if has_labels and r is not None else None)) for t, c, r in rows}
    return {t: {"count": found.get(t, (0, None))[0], "anomaly_rate": found.get(t, (0, None))[1]}
            for t in ["Critical", "High", "Medium", "Low"]}


def _evaluate(con, paths: Paths, bundle: ModelBundle, cfg: MobileTriageConfig, rules: MobileRuleConfig,
              has_labels: bool, mode: str, dataset: dict) -> dict:
    s = _pq(paths.scored)
    cols = ["ground_truth_anomaly", "amount", "merchant_category", "triage_score", "ml_fraud_score",
            "ml_fraud_prob", "ml_behaviour_score", "ml_anomaly_score",
            *[c for _, c in APPROACHES if c != "behaviour_flag"], *RULE_COLUMNS]
    test = con.execute(f"SELECT {', '.join(dict.fromkeys(cols))} FROM {s} WHERE split = 'test'").df()
    # Leakage-safe benchmark: the behaviour-only model (no balance fields), thresholded on the
    # validation window - never on test - exactly like the full model.
    behaviour_threshold = bundle.meta.get("behaviour_threshold")
    if behaviour_threshold is None and has_labels and mode == "train":
        valid = con.execute(f"SELECT ground_truth_anomaly, ml_behaviour_score FROM {s} WHERE split = 'valid'").df()
        behaviour_threshold = (E.best_f1_threshold(valid["ground_truth_anomaly"], valid["ml_behaviour_score"])
                               if len(valid) else 50.0)
    behaviour_threshold = float(behaviour_threshold if behaviour_threshold is not None else 50.0)
    test["behaviour_flag"] = (test["ml_behaviour_score"] >= behaviour_threshold).astype("int8")
    split_rows = con.execute(f"""SELECT split, COUNT(*), SUM(ground_truth_anomaly), MIN(step), MAX(step)
                                 FROM {s} GROUP BY 1""").fetchall()
    split = {k: {"rows": int(n), "frauds": int(f or 0), "prevalence": round(float(f or 0) / max(n, 1), 6),
                 "steps": [int(a), int(b)], "days": [round((int(a) - 1) / 24 + 1, 1), round(int(b) / 24, 1)]}
             for k, n, f, a, b in split_rows}
    te = split.get("test")
    test_days = max(1.0, (te["steps"][1] - te["steps"][0] + 1) / 24) if te else 1.0
    y = test["ground_truth_anomaly"].to_numpy(int)
    amt = test["amount"].to_numpy(float)

    comparison = []
    for name, col in APPROACHES:
        pred = test[col].to_numpy(int)
        if has_labels:
            r = E.prf_with_ci(y, pred)
            comparison.append({"approach": name, "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
                               "flagged": int(pred.sum()), "true_positives": r["tp"], "false_positives": r["fp"],
                               "precision_ci": r.get("precision_ci"), "recall_ci": r.get("recall_ci"),
                               "f1_ci": r.get("f1_ci"), "value_recall": E.amount_recall(y, pred, amt)})
        else:
            comparison.append({"approach": name, "precision": None, "recall": None, "f1": None,
                               "flagged": int(pred.sum()), "true_positives": None, "false_positives": None})
    comp = {r["approach"]: r for r in comparison}
    rules_q, tri_q = comp["Fixed rules"]["flagged"], comp["Combined score"]["flagged"]
    hours = (rules_q - tri_q) * cfg.minutes_per_case / 60
    fp_red = None
    if has_labels and comp["Fixed rules"]["false_positives"]:
        fp_red = round((comp["Fixed rules"]["false_positives"] - comp["Combined score"]["false_positives"])
                       / comp["Fixed rules"]["false_positives"] * 100, 2)
    queue = {
        "static_rules_queue": rules_q, "triage_priority_queue": tri_q,
        "queue_reduction_pct": round((rules_q - tri_q) / rules_q * 100, 2) if rules_q else 0.0,
        "false_positive_reduction_pct": fp_red, "minutes_per_case": cfg.minutes_per_case,
        "analyst_hours_saved": round(hours, 1), "cycle_days": round(test_days, 1),
        "analyst_hours_saved_annualized": round(hours * 365 / test_days, 0),
        "additional_true_anomalies_caught": (comp["Combined score"]["true_positives"]
                                             - comp["Fixed rules"]["true_positives"]) if has_labels else None,
        "fraud_value_intercepted": round(float(amt[(y == 1) & (test["priority_flag"].to_numpy() == 1)].sum()), 2)
        if has_labels else None,
    }

    controls = []
    for col in RULE_COLUMNS:
        pred = test[col].to_numpy(int)
        c = E.confusion(y, pred) if has_labels else None
        controls.append({"column": col, "label": RULE_LABELS[col], "flagged": int(pred.sum()),
                         "precision": round(c["tp"] / max(c["tp"] + c["fp"], 1), 4) if c else None,
                         "recall": round(c["tp"] / max(c["tp"] + c["fn"], 1), 4) if c else None,
                         "value_recall": E.amount_recall(y, pred, amt) if has_labels else None})

    by_type = {}
    if has_labels:
        for t, g in test[test["ground_truth_anomaly"] == 1].groupby("merchant_category"):
            by_type[f"fraud_{str(t).lower()}"] = {
                "count": len(g), "static_rules": round(float(g["rule_flag"].mean()), 4),
                "isolation_forest": round(float(g["ml_flag"].mean()), 4),
                "gradient_boosting": round(float(g["gb_flag"].mean()), 4),
                "combined_triage": round(float(g["priority_flag"].mean()), 4)}

    evaluation: dict = {"scope": ("Out-of-time test window" if mode == "train" else "Scored with saved models"),
                        "split": split, "mode": mode}
    if has_labels and y.sum() > 0:
        evaluation["curves"] = {
            "AI fraud model": E.pr_curve(y, test["ml_fraud_score"]),
            "AI model (no balance data)": E.pr_curve(y, test["ml_behaviour_score"]),
            "Unusual-activity detector": E.pr_curve(y, test["ml_anomaly_score"]),
            "Combined score": E.pr_curve(y, test["triage_score"]),
        }
        evaluation["roc"] = {k: E.roc_points(y, test[c]) for k, c in
                             (("AI fraud model", "ml_fraud_score"),
                              ("AI model (no balance data)", "ml_behaviour_score"),
                              ("Unusual-activity detector", "ml_anomaly_score"), ("Combined score", "triage_score"))}
        evaluation["calibration"] = {"test": E.calibration(y, test["ml_fraud_prob"])}
        if mode == "train":
            valid = con.execute(f"SELECT ground_truth_anomaly, ml_fraud_prob FROM {s} WHERE split = 'valid'").df()
            if len(valid) and valid["ground_truth_anomaly"].sum() > 0:
                evaluation["calibration"]["validation"] = E.calibration(valid["ground_truth_anomaly"],
                                                                        valid["ml_fraud_prob"])
        evaluation["capacity"] = {"Combined score": E.capacity_curve(y, test["triage_score"], amt),
                                  "AI fraud model": E.capacity_curve(y, test["ml_fraud_score"], amt),
                                  "Unusual-activity detector": E.capacity_curve(y, test["ml_anomaly_score"], amt)}
        evaluation["importance"] = _importance(con, paths, bundle)
        drain = test["rule_account_drain"].to_numpy(int)
        evaluation["ablation"] = {
            "full_model": {k: evaluation["curves"]["AI fraud model"][k] for k in ("average_precision", "roc_auc")},
            "behaviour_only": {k: evaluation["curves"]["AI model (no balance data)"][k]
                               for k in ("average_precision", "roc_auc")},
            "drain_rule_alone": {k: v for k, v in E.prf_with_ci(y, drain).items() if k in ("precision", "recall")},
            "prevalence_test": round(float(y.mean()), 6),
        }
        tr, te = split.get("train", {}), split.get("test", {})
        if tr and te and tr.get("prevalence"):
            evaluation["prior_shift"] = round(te["prevalence"] / tr["prevalence"], 2)

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pack": "mobile_money", "has_labels": has_labels, "dataset": dataset,
        "comparison": comparison, "queue": queue, "controls": controls,
        "recall_by_anomaly_type": by_type, "risk_tiers": _risk_tiers(con, paths, has_labels),
        "evaluation": evaluation,
        "config": {
            "rule_weight": cfg.rule_weight, "ml_only_weight": cfg.ml_only_weight,
            "critical_threshold": cfg.critical_threshold, "high_threshold": cfg.high_threshold,
            "medium_threshold": cfg.medium_threshold, "minutes_per_case": cfg.minutes_per_case,
            "contamination": cfg.if_contamination, "n_estimators": cfg.n_estimators_if,
            "random_state": cfg.random_state, "features": FULL_FEATURES, "behaviour_features": BEHAVIOUR_FEATURES,
            "gb_threshold": round(bundle.gb_threshold, 3), "if_threshold": round(bundle.if_threshold, 6),
            "behaviour_threshold": round(behaviour_threshold, 3),
            "negative_sample_rate": cfg.negative_sample_rate, "rules": rules.to_dict(),
        },
    }


def _importance(con, paths: Paths, bundle: ModelBundle, negatives: int = 60_000) -> dict:
    from sklearn.inspection import permutation_importance

    keep = max(1, int(1000 * negatives / max(1, con.execute(
        f"SELECT COUNT(*) FROM {_pq(paths.scored)} WHERE split = 'test'").fetchone()[0])))
    frame = con.execute(f"""SELECT {', '.join(FULL_FEATURES)}, ground_truth_anomaly FROM {_pq(paths.scored)}
                            WHERE split = 'test' AND (ground_truth_anomaly = 1
                                  OR (row_id * 2654435761) % 1000 < {keep})""").df()
    y = frame["ground_truth_anomaly"].to_numpy(int)
    if y.sum() == 0 or y.sum() == len(y):
        return {}
    out = {}
    for name, model, feats in (("AI fraud model", bundle.hgb_full, FULL_FEATURES),
                               ("AI model (no balance data)", bundle.hgb_behaviour, BEHAVIOUR_FEATURES)):
        r = permutation_importance(model, frame[feats].to_numpy(np.float32), y, scoring="average_precision",
                                   n_repeats=3, random_state=42, n_jobs=1)
        order = np.argsort(-r.importances_mean)
        out[name] = [{"feature": feats[i], "importance": round(float(r.importances_mean[i]), 5),
                      "std": round(float(r.importances_std[i]), 5)} for i in order]
    return out


def _model_card(paths: Paths, metrics: dict, bundle: ModelBundle) -> None:
    ev, comp = metrics["evaluation"], {r["approach"]: r for r in metrics["comparison"]}
    names = {"train": "Learning days", "valid": "Tuning days", "test": "Test days"}
    lines = [f"# Kestrel AI report - mobile money (version {bundle.meta.get('model_version', '1.0.0')})", "",
             f"Created {metrics['generated_at']} by the PaySim steps, version {PIPELINE_VERSION}.", "",
             "## What it is for",
             "Putting mobile money payments in order of fraud risk so staff review the riskiest first. "
             "The scores help a person decide - they never replace that decision.",
             "", "## The data it learned from",
             f"- Data: {metrics['dataset']['name']} ({metrics['dataset']['transactions']:,} payments)",
             "- The AI learns on the earliest days, its settings are tuned on the next days, and it is tested on "
             "the last days, which it has never seen."]
    for k in ("train", "valid", "test"):
        if k in ev["split"]:
            s = ev["split"][k]
            lines.append(f"- {names[k]}: hours {s['steps'][0]}-{s['steps'][1]} · {s['rows']:,} payments · "
                         f"{s['frauds']:,} fraud ({s['prevalence']:.3%})")
    lines += ["", "## Results on the test days", "",
              "*Alerts that were fraud* = of the payments flagged, the share that really were fraud (precision). "
              "*Fraud caught* = of all the fraud, the share that was flagged (recall). *Overall score* balances "
              "the two (F1).", "",
              "| Approach | Alerts that were fraud | Fraud caught | Overall score | Alerts | Fraud money caught |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in metrics["comparison"]:
        if r["precision"] is not None:
            lines.append(f"| {r['approach']} | {r['precision']:.1%} | {r['recall']:.1%} | {r['f1']:.3f} | "
                         f"{r['flagged']:,} | {(r.get('value_recall') or 0):.1%} |")
    ab = ev.get("ablation", {})
    if ab:
        lines += ["", "## Why the results look so good",
                  f"- With balance information the AI scores {ab['full_model']['average_precision']:.4f} out of 1 "
                  f"(PR-AUC); without it, {ab['behaviour_only']['average_precision']:.4f}.",
                  f"- The \"account emptied\" rule on its own: {ab['drain_rule_alone']['precision']:.1%} of its "
                  f"alerts were fraud and it caught {ab['drain_rule_alone']['recall']:.1%} of fraud. In this example "
                  "data the balances almost give fraud away; real bank data won't. Treat the results without "
                  "balance information as the realistic estimate."]
    beh = comp.get("AI model (no balance data)")
    if beh and beh["precision"] is not None:
        lines += [f"- The AI without balance information: {beh['precision']:.1%} of its alerts were fraud and it "
                  f"caught {beh['recall']:.1%} of fraud (overall score {beh['f1']:.3f}) - the cautious benchmark."]
    lines += ["", "## Things to keep in mind",
              "- PaySim is made-up example data; the numbers show how the method works, not how it would do at a "
              "real bank.",
              f"- There was {ev.get('prior_shift', 'n/a')}x more fraud in the test days than the learning days; "
              "the AI's chances are tuned to the learning days.",
              "- Information about the receiver only uses earlier payments (and the same hour), never the future.",
              f"- The combined score sends {comp['Combined score']['flagged']:,} cases for review in the test days."]
    (paths.models / "MODEL_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def find_source(folder: Path | None = None) -> Path:
    """The PaySim CSV in dataset/, whatever it is called.

    Kaggle ships it as PS_20174392719_1491204439457_log.csv; any CSV whose header has the
    PaySim columns is accepted, so it never needs renaming."""
    folder = Path(folder or DEFAULT_SOURCE.parent)
    if folder == DEFAULT_SOURCE.parent and DEFAULT_SOURCE.exists():
        return DEFAULT_SOURCE
    for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            header = {c.strip().strip('"') for c in fh.readline().split(",")}
        if PAYSIM_HEADER <= header:
            return path
    return DEFAULT_SOURCE


def run(source: Path | str = DEFAULT_SOURCE, out_dir: Path | str = DEFAULT_OUT, mode: str = "train",
        models_dir: Path | str | None = None, name: str | None = None, force: bool = False,
        rules: MobileRuleConfig = MobileRuleConfig(), cfg: MobileTriageConfig = MobileTriageConfig(),
        verbose: bool = True, log: Callable[[str], None] | None = None) -> dict:
    """Run the pipeline end to end and return the manifest."""
    if mode not in ("train", "score"):
        raise ValueError("mode must be 'train' or 'score'")
    log = log or (print if verbose else (lambda _m: None))
    source, paths = Path(source), Paths(Path(out_dir))
    paths.root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    stages = _Stages(log)

    fp = stages.run("fingerprint", lambda: ingest.fingerprint(source), detail=source.name)
    cfg_hash = _config_hash(rules, cfg)
    if paths.manifest.exists() and not force:
        old = json.loads(paths.manifest.read_text(encoding="utf-8"))
        outputs_ok = all(Path(paths.root / p).exists() for p in old.get("outputs", {}).values())
        if (old.get("source", {}).get("sha256") == fp["sha256"] and old.get("config_hash") == cfg_hash
                and old.get("mode") == mode and old.get("pipeline_version") == PIPELINE_VERSION and outputs_ok):
            log("Source and configuration unchanged - outputs are up to date (use --force to rebuild).")
            old["cached"] = True
            return old

    con = _connect(paths)
    try:
        bronze = stages.run("bronze", lambda: ingest.write_bronze(source, paths.bronze), paths.bronze,
                            "typed Parquet with lineage ids")
        has_labels = bool(bronze["has_labels"])
        report = stages.run("contract", lambda: _contract(con, paths), paths.quality, "data-quality checks")
        stages.run("silver", lambda: (_copy(con, silver_sql(_pq(paths.bronze), rules, score_only=(mode == "score")),
                                            paths.silver, order_by="row_id"),
                                      {"rows": bronze["rows"]})[1], paths.silver, "features + controls")
        if mode == "train":
            if not has_labels:
                raise ValueError("Training needs an `isFraud` label column; use mode='score' for unlabelled data.")
            bundle = stages.run("train", lambda: _train(con, paths, cfg), paths.models / "model_meta.json",
                                "gradient boosting x2 + isolation forest")
        else:
            mdir = Path(models_dir) if models_dir else DEFAULT_OUT / "models"
            bundle = stages.run("load_models", lambda: ModelBundle.load(mdir), detail=str(mdir))
            if paths.models.resolve() != mdir.resolve():
                shutil.copytree(mdir, paths.models, dirs_exist_ok=True)
        stages.run("score", lambda: _score(paths, bundle, cfg, rules), paths.scored, "chunked, out-of-core")
        stages.run("gold", lambda: _gold(con, paths), paths.app_frame, "working set, hourly, what-if")
        in_dataset_dir = Path(source).resolve().parent == DEFAULT_SOURCE.parent.resolve()
        dataset = _dataset_facts(con, paths, name or ("PaySim mobile money" if in_dataset_dir
                                                       else Path(source).stem))
        metrics = stages.run("evaluate", lambda: _evaluate(con, paths, bundle, cfg, rules, has_labels, mode, dataset),
                             detail="out-of-time test window")
        metrics["quality"] = {"passed": report["passed"], **report["summary"]}
        tmp = paths.metrics.with_suffix(".tmp")
        tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, paths.metrics)
        if has_labels and "ablation" in metrics["evaluation"]:
            _model_card(paths, metrics, bundle)
    finally:
        con.close()
        shutil.rmtree(paths.tmp, ignore_errors=True)

    manifest = {
        "dataset_id": paths.root.name, "name": metrics["dataset"]["name"], "pack": "mobile_money", "mode": mode,
        "source": fp, "config_hash": cfg_hash, "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.perf_counter() - t_start, 1), "has_labels": has_labels,
        "rows": {"bronze": bronze["rows"], "app_frame": next((s.get("rows") for s in stages.items
                                                              if s["stage"] == "gold"), None)},
        "stages": stages.items, "versions": _versions(),
        "outputs": {k: getattr(paths, k).relative_to(paths.root).as_posix()
                    for k in ("bronze", "silver", "scored", "app_frame", "hourly", "whatif", "metrics", "quality")},
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Finished in {manifest['seconds']}s -> {paths.root}")
    return manifest


def reevaluate(out_dir: Path | str = DEFAULT_OUT, rules: MobileRuleConfig = MobileRuleConfig(),
               cfg: MobileTriageConfig = MobileTriageConfig(), log: Callable[[str], None] = print) -> dict:
    """Re-run only the evaluation stage on existing gold outputs (no re-scoring)."""
    paths = Paths(Path(out_dir))
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    bundle = ModelBundle.load(paths.models)
    con = _connect(paths)
    try:
        t0 = time.perf_counter()
        old = json.loads(paths.metrics.read_text(encoding="utf-8"))
        metrics = _evaluate(con, paths, bundle, cfg, rules, manifest["has_labels"], manifest["mode"],
                            old["dataset"])
        metrics["quality"] = old.get("quality", {})
        paths.metrics.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
        if manifest["has_labels"] and "ablation" in metrics["evaluation"]:
            _model_card(paths, metrics, bundle)
        secs = round(time.perf_counter() - t0, 2)
    finally:
        con.close()
        shutil.rmtree(paths.tmp, ignore_errors=True)
    for st in manifest["stages"]:
        if st["stage"] == "evaluate":
            st["seconds"] = secs
    paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Re-evaluated in {secs}s")
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Kestrel: prepare and check the PaySim mobile money data")
    ap.add_argument("--source", default=None,
                    help="PaySim-shaped CSV / TSV / Parquet file (default: the PaySim CSV found in dataset/)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output directory (default data/paysim)")
    ap.add_argument("--mode", choices=["train", "score"], default="train")
    ap.add_argument("--models", default=None, help="trained models directory for --mode score")
    ap.add_argument("--name", default=None, help="display name for the dataset")
    ap.add_argument("--force", action="store_true", help="rebuild even if the source is unchanged")
    ap.add_argument("--evaluate-only", action="store_true", help="re-run only the evaluation stage")
    args = ap.parse_args(argv)
    try:
        if args.evaluate_only:
            reevaluate(args.out)
            m = {}
        else:
            m = run(args.source or find_source(), args.out, args.mode, args.models, args.name, args.force)
    except (ingest.IngestError, quality.ContractViolation, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    metrics = json.loads((Path(args.out) / "metrics.json").read_text(encoding="utf-8"))
    print("\nApproach                 Precision  Recall     F1   Flagged   Value recall")
    for r in metrics["comparison"]:
        if r["precision"] is None:
            print(f"{r['approach']:<23} {'n/a':>9} {'n/a':>7} {'n/a':>6} {r['flagged']:>9,}")
        else:
            print(f"{r['approach']:<23} {r['precision']:>9.3f} {r['recall']:>7.3f} {r['f1']:>6.3f} "
                  f"{r['flagged']:>9,} {(r.get('value_recall') or 0):>13.1%}")
    if m.get("cached"):
        print("(cached)")


if __name__ == "__main__":
    main()
