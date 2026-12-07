"""Veri yükleme ve tabakalı %60/%20/%20 bölme."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_credit(path=None):
    """Give Me Some Credit `cs-training.csv` -> (X, y)."""
    path = Path(path) if path else config.RAW_DIR / "cs-training.csv"
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed") or c == ""], errors="ignore")
    return df[config.CREDIT_FEATURES].astype(float), df[config.CREDIT_TARGET].astype(int)


def load_fraud(path=None):
    """ULB `creditcard.csv` -> (X, y). Dosya yoksa OpenML (id 1597) aynasından indirir ve kaydeder."""
    path = Path(path) if path else config.RAW_DIR / "creditcard.csv"
    if path.exists():
        df = pd.read_csv(path)
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=1597, as_frame=True).frame
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    y = df[config.FRAUD_TARGET].astype(str).str.strip("'").astype(int)
    return df[config.FRAUD_FEATURES].astype(float), y.rename(config.FRAUD_TARGET)


def split_data(X, y, random_state=config.RANDOM_STATE):
    """Tabakalı %60 eğitim / %20 doğrulama / %20 test."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=random_state)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=random_state)
    return {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}
