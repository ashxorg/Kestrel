"""
Model evaluation utilities shared by every dataset.

Everything returns plain JSON-serialisable structures so results can be written to
`metrics.json`, rendered in the console and asserted in tests.

Bootstrap confidence intervals use the exact multinomial shortcut: resampling n
i.i.d. rows with replacement is equivalent to drawing the four confusion-matrix
cell counts from Multinomial(n, observed proportions). That makes 2,000 resamples
of a 1.2M-row test set effectively free.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def _arr(x) -> np.ndarray:
    return np.asarray(x)


def confusion(y, pred) -> dict:
    y, pred = _arr(y).astype(bool), _arr(pred).astype(bool)
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(y.size - tp - fp - fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _prf(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, dtype=float) for v in (tp, fp, fn))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f


def prf_with_ci(y, pred, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Precision / recall / F1 with percentile bootstrap intervals."""
    c = confusion(y, pred)
    n = sum(c.values())
    p, r, f = (float(v) for v in _prf(c["tp"], c["fp"], c["fn"]))
    out = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), **c}
    if n == 0:
        return out
    rng = np.random.default_rng(seed)
    probs = np.array([c["tp"], c["fp"], c["fn"], c["tn"]], dtype=float) / n
    draws = rng.multinomial(n, probs, size=n_boot)
    bp, br, bf = _prf(draws[:, 0], draws[:, 1], draws[:, 2])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for name, arr in (("precision", bp), ("recall", br), ("f1", bf)):
        out[f"{name}_ci"] = [round(float(np.percentile(arr, lo)), 4), round(float(np.percentile(arr, hi)), 4)]
    return out


def amount_recall(y, pred, amount) -> float | None:
    """Share of fraudulent *value* intercepted (what a fraud team is measured on)."""
    y, pred, amount = _arr(y).astype(bool), _arr(pred).astype(bool), _arr(amount).astype(float)
    total = amount[y].sum()
    return round(float(amount[y & pred].sum() / total), 4) if total > 0 else None


def _thin(xs: np.ndarray, ys: np.ndarray, max_points: int, extra: np.ndarray | None = None):
    if xs.size <= max_points:
        idx = np.arange(xs.size)
    else:
        idx = np.unique(np.linspace(0, xs.size - 1, max_points).round().astype(int))
    out = [xs[idx], ys[idx]]
    if extra is not None:
        out.append(extra[np.minimum(idx, extra.size - 1)])
    return out


def pr_curve(y, score, max_points: int = 160) -> dict:
    y, score = _arr(y).astype(int), _arr(score).astype(float)
    if y.sum() == 0 or y.sum() == y.size:
        return {"precision": [], "recall": [], "thresholds": [], "average_precision": None, "roc_auc": None}
    prec, rec, thr = precision_recall_curve(y, score)
    rec_t, prec_t, thr_t = _thin(rec, prec, max_points, np.append(thr, thr[-1] if thr.size else 0))
    return {
        "precision": [round(float(v), 4) for v in prec_t],
        "recall": [round(float(v), 4) for v in rec_t],
        "thresholds": [round(float(v), 4) for v in thr_t],
        "average_precision": round(float(average_precision_score(y, score)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "prevalence": round(float(y.mean()), 6),
    }


def roc_points(y, score, max_points: int = 160) -> dict:
    y, score = _arr(y).astype(int), _arr(score).astype(float)
    if y.sum() == 0 or y.sum() == y.size:
        return {"fpr": [], "tpr": []}
    fpr, tpr, _ = roc_curve(y, score)
    fpr_t, tpr_t = _thin(fpr, tpr, max_points)
    return {"fpr": [round(float(v), 5) for v in fpr_t], "tpr": [round(float(v), 4) for v in tpr_t]}


def calibration(y, prob, bins: int = 10) -> dict:
    """Reliability table on quantile bins of predicted probability (prob in [0, 1])."""
    y, prob = _arr(y).astype(float), np.clip(_arr(prob).astype(float), 0, 1)
    # Quantile bins collapse when most scores are ~0; fall back to the distinct edges.
    edges = np.unique(np.quantile(prob, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, edges.size - 2)
    rows = []
    for b in range(edges.size - 1):
        m = idx == b
        if m.any():
            rows.append({"predicted": round(float(prob[m].mean()), 5), "observed": round(float(y[m].mean()), 5),
                         "n": int(m.sum())})
    brier = float(np.mean((prob - y) ** 2))
    return {"bins": rows, "brier": round(brier, 6)}


def capacity_curve(y, score, amount, capacities: list[int] | None = None) -> list[dict]:
    """Recall and value recall if analysts can only review the top-K scored alerts."""
    y, score, amount = _arr(y).astype(bool), _arr(score).astype(float), _arr(amount).astype(float)
    order = np.argsort(-score, kind="stable")
    ys, amts = y[order], amount[order]
    cum_tp, cum_val = np.cumsum(ys), np.cumsum(np.where(ys, amts, 0.0))
    total_pos, total_val = max(int(y.sum()), 1), max(float(amount[y].sum()), 1e-9)
    if capacities is None:
        top = min(y.size, max(50_000, 4 * int(y.sum())))
        capacities = sorted({int(k) for k in np.unique(np.geomspace(10, max(top, 11), 40).round()) if k <= y.size})
    out = []
    for k in capacities:
        k = int(min(k, y.size))
        if k <= 0:
            continue
        tp = int(cum_tp[k - 1])
        out.append({"k": k, "recall": round(tp / total_pos, 4), "precision": round(tp / k, 4),
                    "value_recall": round(float(cum_val[k - 1]) / total_val, 4)})
    return out


def best_f1_threshold(y, score) -> float:
    """Threshold on `score` that maximises F1 (used on a validation slice, never on test)."""
    y, score = _arr(y).astype(int), _arr(score).astype(float)
    if y.sum() == 0:
        return float(np.max(score)) + 1.0
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)[:-1]
    return float(thr[int(np.argmax(f1))])
