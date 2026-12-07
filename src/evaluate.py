"""Test metrikleri ve bootstrap güven aralıkları."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.thresholds import total_cost

METRICS = ["f1", "roc_auc", "pr_auc", "precision", "recall", "error_rate", "total_cost"]


def compute_metrics(y, proba, thr, c_fn=1, c_fp=1):
    y, proba = np.asarray(y), np.asarray(proba)
    pred = (proba >= thr).astype(int)
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "error_rate": float((pred != y).mean()),
        "total_cost": total_cost(y, pred, c_fn, c_fp),
    }


def _metric(y, proba, thr, metric, c_fn, c_fp):
    return compute_metrics(y, proba, thr, c_fn, c_fp)[metric]


def _resamples(y, n, seed):
    """Tek sınıf içeren örneklemleri atlayan bootstrap indeksleri."""
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while len(out) < n and tries < n * 20:
        idx = rng.integers(0, len(y), len(y))
        tries += 1
        if 0 < y[idx].sum() < len(idx):
            out.append(idx)
    return out


def _sub(c, idx):
    return c[idx] if np.ndim(c) else c


def bootstrap_ci(y, proba, thr, metric, n=1000, c_fn=1, c_fp=1, seed=0):
    y, proba = np.asarray(y), np.asarray(proba)
    c_fn = np.asarray(c_fn, dtype=float)
    vals = [_metric(y[i], proba[i], thr, metric, _sub(c_fn, i), c_fp) for i in _resamples(y, n, seed)]
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_diff(y, proba_a, proba_b, thr_a, thr_b, metric, n=1000, c_fn=1, c_fp=1, seed=0):
    """b - a farkının ortalaması ve %95 GA (aynı örneklemler iki modele de uygulanır)."""
    y, pa, pb = np.asarray(y), np.asarray(proba_a), np.asarray(proba_b)
    c_fn = np.asarray(c_fn, dtype=float)
    d = [_metric(y[i], pb[i], thr_b, metric, _sub(c_fn, i), c_fp) - _metric(y[i], pa[i], thr_a, metric, _sub(c_fn, i), c_fp)
         for i in _resamples(y, n, seed)]
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def bootstrap_all(y, proba, thresholds, n=1000, c_fn=1, c_fp=1, seed=0):
    """Tüm metrikler ve birden çok eşik için tek bootstrap turu.

    thresholds: {"f1": t1, "cost": t2} -> {"f1": {metric: (mean, lo, hi)}, ...}
    """
    y, proba = np.asarray(y), np.asarray(proba)
    c_fn = np.asarray(c_fn, dtype=float)
    vals = {k: {m: [] for m in METRICS} for k in thresholds}
    for i in _resamples(y, n, seed):
        yi, pi = y[i], proba[i]
        auc, ap = roc_auc_score(yi, pi), average_precision_score(yi, pi)
        for k, t in thresholds.items():
            pred = (pi >= t).astype(int)
            v = vals[k]
            v["roc_auc"].append(auc)
            v["pr_auc"].append(ap)
            v["f1"].append(f1_score(yi, pred, zero_division=0))
            v["precision"].append(precision_score(yi, pred, zero_division=0))
            v["recall"].append(recall_score(yi, pred, zero_division=0))
            v["error_rate"].append(float((pred != yi).mean()))
            v["total_cost"].append(total_cost(yi, pred, _sub(c_fn, i), c_fp))
    return {k: {m: (float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) for m, a in d.items()}
            for k, d in vals.items()}
