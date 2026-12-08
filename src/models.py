"""Sınıflandırıcılar ve uçtan uca Pipeline fabrikası: prep -> hybrid -> clf."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import config
from src.hybrid import HybridFeatureGenerator
from src.preprocess import build_preprocessor

MODEL_NAMES = ["logreg", "knn", "svm", "dtree", "rf", "xgb", "lgbm", "mlp"]
SUBSAMPLED_MODELS = {"svm", "knn", "mlp"}  # büyük veride yavaş / sınıf ağırlığı yok -> alt örneklem
RS = config.RANDOM_STATE


def build_model(name, params, pos_weight=1.0):
    p = dict(params)
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RS, **p)
    if name == "knn":
        return KNeighborsClassifier(**p)
    if name == "svm":
        return SVC(probability=True, class_weight="balanced", random_state=RS, **p)
    if name == "dtree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=RS, **p)
    if name == "rf":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RS, **{"n_estimators": 200, **p})
    if name == "xgb":
        return XGBClassifier(scale_pos_weight=pos_weight, eval_metric="aucpr", n_jobs=-1, random_state=RS,
                             **{"n_estimators": 300, **p})
    if name == "lgbm":
        return LGBMClassifier(is_unbalance=True, n_jobs=-1, random_state=RS, verbose=-1, **{"n_estimators": 300, **p})
    if name == "mlp":
        return MLPClassifier(max_iter=300, early_stopping=True, random_state=RS, **p)
    raise ValueError(f"Bilinmeyen model: {name}")


def suggest_params(name, trial):
    """Optuna arama uzayları (makalenin Experimental Setup bölümüne yazılır)."""
    s = trial
    if name == "logreg":
        return {"C": s.suggest_float("C", 1e-3, 10, log=True)}
    if name == "knn":
        return {"n_neighbors": s.suggest_int("n_neighbors", 3, 51, step=2),
                "weights": s.suggest_categorical("weights", ["uniform", "distance"])}
    if name == "svm":
        return {"C": s.suggest_float("C", 1e-2, 10, log=True), "gamma": s.suggest_categorical("gamma", ["scale", 0.01, 0.1])}
    if name == "dtree":
        return {"max_depth": s.suggest_int("max_depth", 3, 15), "min_samples_leaf": s.suggest_int("min_samples_leaf", 5, 200, log=True)}
    if name == "rf":
        return {"max_depth": s.suggest_int("max_depth", 4, 20), "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 50, log=True),
                "max_features": s.suggest_categorical("max_features", ["sqrt", 0.5])}
    if name in ("xgb", "lgbm"):
        p = {"learning_rate": s.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "subsample": s.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": s.suggest_float("colsample_bytree", 0.5, 1.0)}
        if name == "xgb":
            p["max_depth"] = s.suggest_int("max_depth", 3, 10)
        else:
            p["num_leaves"] = s.suggest_int("num_leaves", 15, 127, log=True)
            p["subsample_freq"] = 1
        return p
    if name == "mlp":
        return {"hidden_layer_sizes": tuple(int(h) for h in s.suggest_categorical("hidden_layer_sizes", ["64", "128", "64-32", "128-64"]).split("-")),
                "alpha": s.suggest_float("alpha", 1e-5, 1e-2, log=True),
                "learning_rate_init": s.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)}
    raise ValueError(name)


def make_hybrid(variant, n_clusters=4):
    flags = {"baseline": (False, False), "hybrid": (True, True), "+if": (True, False), "+km": (False, True), "+both": (True, True)}
    use_if, use_km = flags[variant]
    return HybridFeatureGenerator(use_iforest=use_if, use_kmeans=use_km, n_clusters=n_clusters)


def make_pipeline(dataset, model_name, variant, params, n_clusters=4, pos_weight=1.0):
    return Pipeline([("prep", build_preprocessor(dataset)),
                     ("hybrid", make_hybrid(variant, n_clusters)),
                     ("clf", build_model(model_name, params, pos_weight))])


def subsample(X, y, max_rows=20000, random_state=RS):
    """Tüm pozitifleri koruyarak en fazla `max_rows` satır."""
    if len(X) <= max_rows:
        return X, y
    pos = y.index[y == 1]
    neg = y.index[y == 0]
    if len(pos) >= max_rows:  # pozitifler tek başına sınırı aşıyorsa sınıf oranını koruyan tabakalı örneklem
        from sklearn.model_selection import train_test_split
        Xs, _, ys, _ = train_test_split(X, y, train_size=max_rows, stratify=y, random_state=random_state)
        return Xs, ys
    n_neg = max(max_rows - len(pos), 0)
    rng = np.random.default_rng(random_state)
    keep = pos.append(pd.Index(rng.choice(neg, n_neg, replace=False)))
    keep = keep[rng.permutation(len(keep))]
    return X.loc[keep], y.loc[keep]
