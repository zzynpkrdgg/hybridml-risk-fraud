import numpy as np
import pytest

from src.hybrid import HybridFeatureGenerator, choose_k


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(400, 5))


@pytest.mark.parametrize("use_if,use_km,extra", [(False, False, 0), (True, False, 1), (False, True, 1 + 3), (True, True, 2 + 3)])
def test_output_width(X, use_if, use_km, extra):
    g = HybridFeatureGenerator(use_iforest=use_if, use_kmeans=use_km, n_clusters=3).fit(X)
    out = g.transform(X)
    assert out.shape == (len(X), X.shape[1] + extra)
    assert len(g.get_feature_names_out([f"x{i}" for i in range(5)])) == out.shape[1]


def test_transform_does_not_refit(X):
    g = HybridFeatureGenerator(n_clusters=3).fit(X)
    centers = g.kmeans_.cluster_centers_.copy()
    offset = g.iforest_.offset_
    g.transform(X * 10 + 5)
    assert np.array_equal(g.kmeans_.cluster_centers_, centers)
    assert g.iforest_.offset_ == offset


def test_outlier_gets_lower_if_score(X):
    g = HybridFeatureGenerator(use_kmeans=False).fit(X)
    pts = np.vstack([np.zeros(5), np.full(5, 8.0)])
    s = g.transform(pts)[:, -1]
    assert s[1] < s[0]


def test_choose_k_columns(X):
    df = choose_k(X, range(2, 5))
    assert list(df.columns) == ["k", "inertia", "silhouette"] and len(df) == 3
