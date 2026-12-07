import numpy as np
import pandas as pd
import pytest

import config

from config import CREDIT_FEATURES, FRAUD_FEATURES


def make_credit_df(n=500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines": rng.exponential(0.4, n),
        "age": rng.integers(21, 90, n),
        "NumberOfTime30-59DaysPastDueNotWorse": rng.poisson(0.3, n),
        "DebtRatio": rng.exponential(0.5, n),
        "MonthlyIncome": rng.normal(6000, 2000, n).clip(0),
        "NumberOfOpenCreditLinesAndLoans": rng.poisson(8, n),
        "NumberOfTimes90DaysLate": rng.poisson(0.2, n),
        "NumberRealEstateLoansOrLines": rng.poisson(1, n),
        "NumberOfTime60-89DaysPastDueNotWorse": rng.poisson(0.1, n),
        "NumberOfDependents": rng.poisson(1, n).astype(float),
    })[CREDIT_FEATURES]
    df.loc[rng.choice(n, n // 10, replace=False), "MonthlyIncome"] = np.nan
    df.loc[rng.choice(n, n // 20, replace=False), "NumberOfDependents"] = np.nan
    df.loc[rng.choice(n, 3, replace=False), "NumberOfTimes90DaysLate"] = 98
    logit = -2.6 + 1.2 * df["NumberOfTimes90DaysLate"].clip(0, 3) + 1.5 * df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 2)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="SeriousDlqin2yrs")
    return df, y


def make_fraud_df(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.02).astype(int)
    V = rng.normal(0, 1, (n, 28)) + y[:, None] * rng.normal(2.5, 0.5, 28)
    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
    df["Amount"] = rng.exponential(80, n) + y * 200
    return df[FRAUD_FEATURES], pd.Series(y, name="Class")


@pytest.fixture
def credit_df():
    return make_credit_df()


@pytest.fixture
def fraud_df():
    return make_fraud_df()


@pytest.fixture(scope="session")
def quick_credit_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    mp = pytest.MonkeyPatch()
    for name in ("RAW_DIR", "MODELS_DIR", "RESULTS_DIR", "FIGURES_DIR"):
        (root / name).mkdir()
        mp.setattr(config, name, root / name)
    X, y = make_credit_df(n=1500, seed=1)
    pd.concat([y, X], axis=1).to_csv(root / "RAW_DIR" / "cs-training.csv")
    from src.run_experiments import run
    run("credit", quick=True)
    yield root
    mp.undo()


