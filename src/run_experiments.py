"""Tüm deney hattı: python -m src.run_experiments --dataset {credit,fraud,all} [--quick]

Çıktılar: models/, results/, figures/ (yollar config.py'den).
"""
import argparse
import time

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

import config
from src import figures
from src.data import load_credit, load_fraud, split_data
from src.evaluate import METRICS, bootstrap_all, paired_bootstrap_diff
from src.hybrid import choose_k
from src.models import MODEL_NAMES, SUBSAMPLED_MODELS, make_pipeline, subsample, suggest_params
from src.preprocess import build_preprocessor, mutual_info_ranking
from src.thresholds import cost_threshold, f1_threshold
from src.tune import tune

FULL = dict(n_trials=25, slow_trials=10, timeout=600, n_boot=1000, k_range=range(2, 11), max_rows=None,
            tune_rows=50000, sub_rows=20000)
QUICK = dict(n_trials=2, slow_trials=2, timeout=60, n_boot=50, k_range=range(2, 5), max_rows=5000,
             tune_rows=5000, sub_rows=2000)


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _cost_fn(dataset, X):
    return X["Amount"].to_numpy() if dataset == "fraud" else config.COSTS["credit"]["fn"]


def run(dataset, quick=False):
    cfg = QUICK if quick else FULL
    for d in (config.MODELS_DIR, config.RESULTS_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    R, F, M = config.RESULTS_DIR, config.FIGURES_DIR, config.MODELS_DIR
    c_fp = config.COSTS[dataset]["fp"]

    X, y = load_credit() if dataset == "credit" else load_fraud()
    if cfg["max_rows"]:
        X, y = subsample(X, y, cfg["max_rows"])
    parts = split_data(X, y)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = parts["train"], parts["val"], parts["test"]
    pos_weight = float((ytr == 0).sum() / ytr.sum())
    _log(f"{dataset}: train={len(Xtr)} val={len(Xva)} test={len(Xte)} pos_rate={y.mean():.4f}")

    mutual_info_ranking(Xtr, ytr).rename_axis("feature").reset_index().to_csv(R / f"mutual_info_{dataset}.csv", index=False)
    Xtr_pre = build_preprocessor(dataset).fit_transform(Xtr)
    kdf = choose_k(Xtr_pre, cfg["k_range"])
    kdf.to_csv(R / f"kmeans_k_{dataset}.csv", index=False)
    k = int(kdf.loc[kdf["silhouette"].idxmax(), "k"])
    figures.kmeans_k(kdf, F / f"kmeans_k_{dataset}.png")
    _log(f"K-Means k={k}")

    rows, val_prauc, test_preds, thr_store, params_store = [], {}, {}, {}, {}
    for name in MODEL_NAMES:
        for variant in ("baseline", "hybrid"):
            t0 = time.time()
            Xfit, yfit = subsample(Xtr, ytr, cfg["sub_rows"]) if name in SUBSAMPLED_MODELS else (Xtr, ytr)
            Xtune, ytune = subsample(Xfit, yfit, cfg["tune_rows"])
            n_trials = cfg["slow_trials"] if name in SUBSAMPLED_MODELS else cfg["n_trials"]
            best = tune(dataset, name, variant, Xtune, ytune, n_trials=n_trials, timeout=cfg["timeout"], n_clusters=k)
            params = suggest_params(name, optuna.trial.FixedTrial(best))
            pipe = make_pipeline(dataset, name, variant, params, n_clusters=k, pos_weight=pos_weight).fit(Xfit, yfit)
            pv = pipe.predict_proba(Xva)[:, 1]
            thr = {"f1": f1_threshold(yva, pv), "cost": cost_threshold(yva, pv, _cost_fn(dataset, Xva), c_fp)}
            from sklearn.metrics import average_precision_score
            val_prauc[(name, variant)] = average_precision_score(yva, pv)
            pt = pipe.predict_proba(Xte)[:, 1]
            test_preds[(name, variant)], thr_store[(name, variant)], params_store[(name, variant)] = pt, thr, params
            ci = bootstrap_all(yte, pt, thr, n=cfg["n_boot"], c_fn=_cost_fn(dataset, Xte), c_fp=c_fp)
            for ttype, t in thr.items():
                row = {"model": name, "variant": variant, "threshold_type": ttype, "threshold": t,
                       "val_pr_auc": val_prauc[(name, variant)]}
                for m in METRICS:
                    row[m], row[f"{m}_lo"], row[f"{m}_hi"] = ci[ttype][m]
                rows.append(row)
            joblib.dump({"pipeline": pipe, "thr_f1": thr["f1"], "thr_cost": thr["cost"], "params": params, "k": k},
                        M / f"{dataset}_{name}_{variant}.joblib")
            _log(f"{name}/{variant}: val PR-AUC={val_prauc[(name, variant)]:.4f} ({time.time() - t0:.0f}s)")

    met = pd.DataFrame(rows)
    met.to_csv(R / f"metrics_{dataset}.csv", index=False)
    cols = ["model", "variant", "f1", "roc_auc", "pr_auc", "precision", "recall", "error_rate", "total_cost"]
    met[met["threshold_type"] == "cost"][cols].to_latex(R / f"metrics_{dataset}.tex", index=False, float_format="%.3f")

    # hibrit - baseline farkı (eşleştirilmiş bootstrap)
    diffs = []
    for name in MODEL_NAMES:
        a, b = (name, "baseline"), (name, "hybrid")
        for metric, ttype in (("pr_auc", "f1"), ("f1", "f1"), ("total_cost", "cost")):
            d, lo, hi = paired_bootstrap_diff(yte, test_preds[a], test_preds[b], thr_store[a][ttype], thr_store[b][ttype],
                                              metric, n=cfg["n_boot"], c_fn=_cost_fn(dataset, Xte), c_fp=c_fp)
            diffs.append({"model": name, "metric": metric, "diff": d, "lo": lo, "hi": hi, "significant": lo > 0 or hi < 0})
    pd.DataFrame(diffs).to_csv(R / f"diff_{dataset}.csv", index=False)

    # ablasyon: hibrit doğrulama PR-AUC'si en iyi 2 model, hibrit için ayarlanmış parametrelerle
    top = sorted(MODEL_NAMES, key=lambda n: -val_prauc[(n, "hybrid")])[:2]
    abl = []
    for name in top:
        for variant in ("baseline", "+if", "+km", "+both"):
            Xfit, yfit = subsample(Xtr, ytr, cfg["sub_rows"]) if name in SUBSAMPLED_MODELS else (Xtr, ytr)
            pipe = make_pipeline(dataset, name, variant, params_store[(name, "hybrid")], n_clusters=k, pos_weight=pos_weight)
            pt = pipe.fit(Xfit, yfit).predict_proba(Xte)[:, 1]
            ci = bootstrap_all(yte, pt, {"x": 0.5}, n=cfg["n_boot"], c_fn=_cost_fn(dataset, Xte), c_fp=c_fp)["x"]["pr_auc"]
            abl.append({"model": name, "variant": variant, "pr_auc": ci[0], "pr_auc_lo": ci[1], "pr_auc_hi": ci[2]})
    abl = pd.DataFrame(abl)
    abl.to_csv(R / f"ablation_{dataset}.csv", index=False)
    figures.ablation_bars(abl, F / f"ablation_{dataset}.png")

    # test tahminleri ve şekiller
    pred_df = pd.DataFrame({f"proba_{n}_{v}": p for (n, v), p in test_preds.items()}, index=Xte.index)
    pred_df.insert(0, "y", yte.to_numpy())
    if dataset == "fraud":
        pred_df.insert(1, "Amount", Xte["Amount"].to_numpy())
    pred_df.to_parquet(R / f"test_predictions_{dataset}.parquet")
    Xte.to_parquet(R / f"test_features_{dataset}.parquet")
    best3 = sorted(MODEL_NAMES, key=lambda n: -val_prauc[(n, "hybrid")])[:3]
    figures.curves(yte, test_preds, best3, "roc", F / f"roc_{dataset}.png")
    figures.curves(yte, test_preds, best3, "pr", F / f"pr_{dataset}.png")
    b = best3[0]
    figures.cost_vs_threshold(yte, {f"{b} (baseline)": test_preds[(b, "baseline")], f"{b} (hybrid)": test_preds[(b, "hybrid")]},
                              _cost_fn(dataset, Xte), c_fp, F / f"cost_threshold_{dataset}.png")

    if dataset == "credit":
        _credit_anomaly(Xtr, Xte, yte)
    _log(f"{dataset} bitti")


def _credit_anomaly(Xtr, Xte, yte):
    """Olağandışı başvuru uyarısı için ayrı IF: modelden bağımsız, sadece eğitim verisiyle."""
    pipe = Pipeline([("prep", build_preprocessor("credit")),
                     ("if", IsolationForest(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1))]).fit(Xtr)
    thr = float(np.percentile(pipe.score_samples(Xtr), config.ANOMALY_PERCENTILE))
    joblib.dump({"pipeline": pipe, "threshold": thr}, config.MODELS_DIR / "credit_anomaly.joblib")
    flag = pipe.score_samples(Xte) < thr
    pd.DataFrame([
        {"group": "flagged", "n": int(flag.sum()), "default_rate": float(yte[flag].mean()) if flag.any() else np.nan},
        {"group": "not_flagged", "n": int((~flag).sum()), "default_rate": float(yte[~flag].mean())},
        {"group": "all", "n": len(yte), "default_rate": float(yte.mean())},
    ]).to_csv(config.RESULTS_DIR / "anomaly_flag_credit.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["credit", "fraud", "all"], default="all")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for d in (["credit", "fraud"] if a.dataset == "all" else [a.dataset]):
        run(d, quick=a.quick)


if __name__ == "__main__":
    main()
