import numpy as np
import pytest

from src.models import MODEL_NAMES, make_pipeline, subsample
from src.tune import tune


@pytest.mark.parametrize("variant", ["baseline", "hybrid"])
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_all_models_fit_predict_proba(fraud_df, name, variant):
    X, y = fraud_df
    pipe = make_pipeline("fraud", name, variant, {}, n_clusters=3, pos_weight=float((y == 0).sum() / y.sum()))
    pipe.fit(X, y)
    p = pipe.predict_proba(X.iloc[:50])
    assert p.shape == (50, 2) and ((p >= 0) & (p <= 1)).all()


def test_model_names():
    assert MODEL_NAMES == ["logreg", "knn", "svm", "dtree", "rf", "xgb", "lgbm", "mlp"]


def test_subsample_keeps_all_positives(fraud_df):
    X, y = fraud_df
    Xs, ys = subsample(X, y, max_rows=500)
    assert ys.sum() == y.sum() and len(Xs) == 500


def test_subsample_max_rows(fraud_df):
    X, y = fraud_df
    Xs, ys = subsample(X, y, max_rows=10000)
    assert len(Xs) == len(X)


def test_tune_returns_dict(credit_df):
    X, y = credit_df
    params = tune("credit", "logreg", "hybrid", X, y, n_trials=2, timeout=60, n_clusters=3)
    assert isinstance(params, dict) and "C" in params


def test_subsample_stratified_when_positives_exceed_max_rows(credit_df):
    X, y = credit_df  # ~%10+ positive
    Xs, ys = subsample(X, y, max_rows=int(y.sum()) // 2)
    assert len(Xs) == int(y.sum()) // 2
    assert 0 < ys.mean() < 1 and abs(ys.mean() - y.mean()) <= 0.05
