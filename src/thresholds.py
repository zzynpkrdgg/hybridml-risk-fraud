"""Karar eşiği seçimi: F1-optimal ve toplam maliyeti en aza indiren eşik."""
import numpy as np
from sklearn.metrics import f1_score

GRID = np.linspace(0.01, 0.99, 99)


def total_cost(y, pred, c_fn, c_fp):
    """C_FN·FN + C_FP·FP. `c_fn` skaler ya da örnek başına (ham işlem tutarı) olabilir."""
    y, pred = np.asarray(y), np.asarray(pred)
    c_fn = np.broadcast_to(np.asarray(c_fn, dtype=float), y.shape)
    fn = (y == 1) & (pred == 0)
    fp = (y == 0) & (pred == 1)
    return float(c_fn[fn].sum() + c_fp * fp.sum())


def f1_threshold(y, proba):
    return float(GRID[np.argmax([f1_score(y, proba >= t, zero_division=0) for t in GRID])])


def cost_threshold(y, proba, c_fn, c_fp):
    return float(GRID[np.argmin([total_cost(y, (proba >= t).astype(int), c_fn, c_fp) for t in GRID])])
