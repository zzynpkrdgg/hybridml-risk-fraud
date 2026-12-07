"""Optuna ile hiperparametre ayarlama: tabakalı 3 katlı CV, amaç PR-AUC."""
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score

import config
from src.models import make_pipeline, suggest_params

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune(dataset, model_name, variant, X, y, n_trials=25, timeout=600, n_clusters=4):
    pos_weight = float((y == 0).sum() / max(y.sum(), 1))
    cv = StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE)

    def objective(trial):
        pipe = make_pipeline(dataset, model_name, variant, suggest_params(model_name, trial), n_clusters, pos_weight)
        return cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=1).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return dict(study.best_params)
