import numpy as np
import pandas as pd

from config import CREDIT_FEATURES
from src.data import load_credit, split_data


def test_split_proportions(fraud_df):
    X, y = fraud_df
    parts = split_data(X, y)
    n = len(X)
    for name, frac in [("train", 0.6), ("val", 0.2), ("test", 0.2)]:
        assert abs(len(parts[name][0]) / n - frac) <= 0.01


def test_split_stratified(credit_df):
    X, y = credit_df
    parts = split_data(X, y)
    for Xp, yp in parts.values():
        assert abs(yp.mean() - y.mean()) <= 0.02


def test_split_disjoint(fraud_df):
    parts = split_data(*fraud_df)
    idx = [set(parts[k][0].index) for k in ("train", "val", "test")]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])


def test_load_credit_columns(tmp_path, credit_df):
    X, y = credit_df
    raw = pd.concat([y, X], axis=1)
    raw.index.name = ""
    p = tmp_path / "cs-training.csv"
    raw.to_csv(p)  # Kaggle file has an unnamed index column first
    Xl, yl = load_credit(p)
    assert list(Xl.columns) == CREDIT_FEATURES
    assert yl.name == "SeriousDlqin2yrs"
    assert len(Xl) == len(X)
