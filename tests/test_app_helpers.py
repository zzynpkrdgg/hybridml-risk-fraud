import joblib
import numpy as np
import pandas as pd
import pytest

import config
from app.helpers import is_unusual, load_artifacts, score, validate_upload
from tests.conftest import make_credit_df


def test_validate_upload_missing_columns_message():
    df = pd.DataFrame({"age": [30], "DebtRatio": [0.2]})
    with pytest.raises(ValueError) as e:
        validate_upload(df, config.CREDIT_FEATURES)
    assert "Eksik sütunlar" in str(e.value) and "MonthlyIncome" in str(e.value)


def test_validate_upload_reorders_and_drops_extra():
    X, _ = make_credit_df(n=5)
    df = X[config.CREDIT_FEATURES[::-1]].assign(extra=1)
    out = validate_upload(df, config.CREDIT_FEATURES)
    assert list(out.columns) == config.CREDIT_FEATURES


def test_load_artifacts_missing_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    assert load_artifacts("credit") is None


def test_score_columns(quick_credit_run):
    art = joblib.load(quick_credit_run / "MODELS_DIR" / "credit_rf_hybrid.joblib")
    X, _ = make_credit_df(n=20)
    out = score(art["pipeline"], X)
    assert list(out.columns) == ["proba", "if_score"] and out["if_score"].notna().all()
    base = joblib.load(quick_credit_run / "MODELS_DIR" / "credit_rf_baseline.joblib")
    assert score(base["pipeline"], X)["if_score"].isna().all()


def test_is_unusual_extreme_applicant(quick_credit_run):
    art = joblib.load(quick_credit_run / "MODELS_DIR" / "credit_anomaly.joblib")
    X, _ = make_credit_df(n=1500, seed=1)
    extreme = (X.max() * 10).to_frame().T
    typical = X.median().to_frame().T
    assert is_unusual(art, extreme)[0]
    assert not is_unusual(art, typical)[0]


def test_load_artifacts_lists_models(quick_credit_run, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", quick_credit_run / "MODELS_DIR")
    monkeypatch.setattr(config, "RESULTS_DIR", quick_credit_run / "RESULTS_DIR")
    a = load_artifacts("credit")
    assert ("rf", "hybrid") in a["models"] and a["anomaly"] is not None and len(a["metrics"]) == 32
    assert a["best"][1] == "hybrid"
