import joblib
import numpy as np
import pandas as pd
import pytest

import config
from tests.conftest import make_credit_df


@pytest.fixture(scope="module")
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


def test_quick_run_creates_outputs(quick_credit_run):
    r = quick_credit_run
    m = pd.read_csv(r / "RESULTS_DIR" / "metrics_credit.csv")
    assert len(m) == 8 * 2 * 2
    assert {"pr_auc", "pr_auc_lo", "pr_auc_hi", "total_cost"} <= set(m.columns)
    assert list((r / "MODELS_DIR").glob("credit_*_hybrid.joblib"))
    assert (r / "FIGURES_DIR" / "roc_credit.png").exists()
    for f in ("diff_credit.csv", "ablation_credit.csv", "kmeans_k_credit.csv", "mutual_info_credit.csv",
              "test_predictions_credit.parquet", "metrics_credit.tex"):
        assert (r / "RESULTS_DIR" / f).exists(), f


def test_credit_anomaly_threshold_flags_about_2_percent(quick_credit_run):
    r = quick_credit_run
    art = joblib.load(r / "MODELS_DIR" / "credit_anomaly.joblib")
    X, _ = make_credit_df(n=1500, seed=1)
    from src.data import split_data
    Xtr = split_data(X, pd.Series(np.r_[np.zeros(1400), np.ones(100)]))["train"][0]
    flagged = (art["pipeline"].score_samples(X) < art["threshold"]).mean()
    assert 0.005 <= flagged <= 0.04
    a = pd.read_csv(r / "RESULTS_DIR" / "anomaly_flag_credit.csv")
    assert list(a["group"]) == ["flagged", "not_flagged", "all"]
