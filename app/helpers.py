"""Streamlit uygulamasının test edilebilir yardımcıları. Uygulama eğitim yapmaz; kayıtlı dosyaları okur."""
import joblib
import numpy as np
import pandas as pd

import config


def load_artifacts(dataset):
    """models/ ve results/ altındaki kayıtları yükler. Eksikse None."""
    mfile = config.RESULTS_DIR / f"metrics_{dataset}.csv"
    paths = sorted(config.MODELS_DIR.glob(f"{dataset}_*_*.joblib"))
    paths = [p for p in paths if p.stem != "credit_anomaly"]
    if not mfile.exists() or not paths:
        return None
    models = {}
    for p in paths:
        _, name, variant = p.stem.split("_", 2)
        models[(name, variant)] = p
    metrics = pd.read_csv(mfile)
    hyb = metrics[(metrics["variant"] == "hybrid") & (metrics["threshold_type"] == "cost")]
    best = (hyb.sort_values("val_pr_auc", ascending=False).iloc[0]["model"], "hybrid")
    anomaly_path = config.MODELS_DIR / "credit_anomaly.joblib"
    out = {
        "models": models,
        "metrics": metrics,
        "best": best,
        "anomaly": joblib.load(anomaly_path) if dataset == "credit" and anomaly_path.exists() else None,
    }
    for key, fname in (("test_X", f"test_features_{dataset}.parquet"), ("test_pred", f"test_predictions_{dataset}.parquet")):
        f = config.RESULTS_DIR / fname
        out[key] = pd.read_parquet(f) if f.exists() else None
    return out


def validate_upload(df, required):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Eksik sütunlar: " + ", ".join(missing))
    return df[required].astype(float)


def score(pipeline, X):
    """Olasılık ve (hibrit modelde) Isolation Forest skoru."""
    proba = pipeline.predict_proba(X)[:, 1]
    hyb = pipeline.named_steps["hybrid"]
    if getattr(hyb, "use_iforest", False):
        if_score = hyb.iforest_.score_samples(pipeline.named_steps["prep"].transform(X))
    else:
        if_score = np.full(len(X), np.nan)
    return pd.DataFrame({"proba": proba, "if_score": if_score}, index=X.index)


def is_unusual(anomaly_artifact, X):
    """Başvuru, eğitim skorlarının en anormal %ANOMALY_PERCENTILE'lik diliminde mi?"""
    return anomaly_artifact["pipeline"].score_samples(X) < anomaly_artifact["threshold"]
