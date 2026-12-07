"""Denetimsiz modellerden hibrit öznitelik üretimi (tasarımın ana katkısı)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

import config


class HybridFeatureGenerator(BaseEstimator, TransformerMixin):
    """X'e Isolation Forest skoru, en yakın K-Means merkezine uzaklık ve one-hot küme ekler.

    Yalnızca `fit` verisiyle (eğitim) öğrenir; `transform` hiçbir durumu değiştirmez.
    """

    def __init__(self, use_iforest=True, use_kmeans=True, n_clusters=4, random_state=config.RANDOM_STATE):
        self.use_iforest = use_iforest
        self.use_kmeans = use_kmeans
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        if self.use_iforest:
            self.iforest_ = IsolationForest(n_estimators=200, random_state=self.random_state, n_jobs=-1).fit(X)
        if self.use_kmeans:
            self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        parts = [X]
        if self.use_iforest:
            parts.append(self.iforest_.score_samples(X)[:, None])
        if self.use_kmeans:
            d = self.kmeans_.transform(X)
            parts.append(d.min(axis=1)[:, None])
            parts.append(np.eye(self.n_clusters)[d.argmin(axis=1)])
        return np.hstack(parts)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)]
        if self.use_iforest:
            names.append("if_score")
        if self.use_kmeans:
            names += ["km_dist"] + [f"km_cluster_{i}" for i in range(self.n_clusters)]
        return np.array(names)


def choose_k(X, k_range=range(2, 11), max_rows=10000, random_state=config.RANDOM_STATE):
    """Dirsek (inertia) ve siluet skoru tablosu."""
    X = np.asarray(X, dtype=float)
    if len(X) > max_rows:
        X = X[np.random.default_rng(random_state).choice(len(X), max_rows, replace=False)]
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)
