import numpy as np

from src.evaluate import bootstrap_ci, compute_metrics, paired_bootstrap_diff
from src.thresholds import cost_threshold, f1_threshold, total_cost


def test_total_cost_scalar():
    assert total_cost(np.array([1, 0, 1]), np.array([0, 1, 1]), 5, 1) == 6


def test_total_cost_per_sample():
    assert total_cost(np.array([1, 0, 1]), np.array([0, 1, 1]), np.array([10, 0, 30]), 1) == 11


def _scores(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(rng.normal(0.3 + 0.35 * y, 0.15), 0, 1)
    return y, p


def test_cost_threshold_prefers_low_threshold_when_fn_expensive():
    y, p = _scores()
    assert cost_threshold(y, p, 100, 1) < f1_threshold(y, p)


def test_error_rate_equals_1_minus_accuracy():
    y, p = _scores()
    m = compute_metrics(y, p, 0.5, 5, 1)
    acc = ((p >= 0.5).astype(int) == y).mean()
    assert np.isclose(m["error_rate"], 1 - acc)
    assert set(m) == {"f1", "roc_auc", "pr_auc", "precision", "recall", "error_rate", "total_cost"}


def test_bootstrap_skips_single_class_samples():
    y = np.array([0] * 200 + [1])
    p = np.random.default_rng(0).random(201)
    mean, lo, hi = bootstrap_ci(y, p, 0.5, "roc_auc", n=200, c_fn=5, c_fp=1)
    assert np.isfinite([mean, lo, hi]).all() and lo <= mean <= hi


def test_paired_diff_zero_for_identical():
    y, p = _scores()
    d, lo, hi = paired_bootstrap_diff(y, p, p, 0.5, 0.5, "pr_auc", n=100)
    assert d == 0 and lo == 0 and hi == 0


def test_bootstrap_all_matches_single():
    from src.evaluate import bootstrap_all
    y, p = _scores()
    out = bootstrap_all(y, p, {"f1": 0.5, "cost": 0.3}, n=50, c_fn=5, c_fp=1)
    assert np.allclose(out["cost"]["recall"], bootstrap_ci(y, p, 0.3, "recall", n=50, c_fn=5, c_fp=1))
    assert np.allclose(out["f1"]["roc_auc"], bootstrap_ci(y, p, 0.5, "roc_auc", n=50, c_fn=5, c_fp=1))
