import numpy as np
import pandas as pd

from src.preprocess import CreditCleaner, FraudCleaner, build_preprocessor, mutual_info_ranking


def test_credit_cleaner_no_nan_after_transform(credit_df):
    X, _ = credit_df
    out = CreditCleaner().fit(X).transform(X)
    assert not out.isna().any().any()


def test_credit_cleaner_96_98_replaced(credit_df):
    X, _ = credit_df
    out = CreditCleaner().fit(X).transform(X)
    for c in ["NumberOfTimes90DaysLate", "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse"]:
        assert not out[c].isin([96, 98]).any()


def test_credit_cleaner_single_row_with_missing_income(credit_df):
    X, _ = credit_df
    cl = CreditCleaner().fit(X)
    row = X.iloc[[0]].copy()
    row["MonthlyIncome"] = np.nan
    row["NumberOfDependents"] = np.nan
    out = build_preprocessor("credit").fit(X).transform(row)
    assert np.isfinite(np.asarray(out)).all()
    assert np.isfinite(cl.transform(row).to_numpy()).all()


def test_fraud_cleaner_hour_range(fraud_df):
    X, _ = fraud_df
    out = FraudCleaner().fit(X).transform(X)
    assert "Time" not in out.columns
    assert out["hour"].between(0, 23).all()
    assert np.allclose(out["Amount"], np.log1p(X["Amount"]))


def test_preprocessor_fit_uses_train_only(credit_df):
    X, _ = credit_df
    tr, va = X.iloc[:300], X.iloc[300:] * 3
    pre = build_preprocessor("credit").fit(tr)
    med = pre.named_steps["clean"].medians_.copy()
    pre.transform(va)
    pd.testing.assert_series_equal(pre.named_steps["clean"].medians_, med)


def test_mutual_info_ranking_sorted(credit_df):
    X, y = credit_df
    r = mutual_info_ranking(X, y)
    assert list(r.index[:0]) == [] and r.is_monotonic_decreasing and len(r) == X.shape[1]
