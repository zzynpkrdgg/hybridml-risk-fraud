"""Makale şekilleri (300 dpi PNG). Renkler sabit sırada; varyant çizgi stiliyle ayrılır."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from src.thresholds import GRID, total_cost

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
STYLE = {"baseline": "--", "hybrid": "-"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "lines.linewidth": 2})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def curves(y, preds, models, kind, path):
    """preds: {(model, variant): proba}; models: en fazla 6 model adı (renk sırası sabit)."""
    fig, ax = plt.subplots(figsize=(3.5, 3))
    for i, m in enumerate(models):
        for v in ("baseline", "hybrid"):
            p = preds[(m, v)]
            if kind == "roc":
                a, b, _ = roc_curve(y, p)
            else:
                b, a, _ = precision_recall_curve(y, p)
            ax.plot(a, b, STYLE[v], color=COLORS[i], label=f"{m} ({v})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate")
    else:
        ax.axhline(np.mean(y), color="#bbbbbb", lw=1)
        ax.set(xlabel="Recall", ylabel="Precision")
    ax.legend(fontsize=6, frameon=False)
    _save(fig, path)


def cost_vs_threshold(y, preds_by_variant, c_fn, c_fp, path):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, (label, p) in enumerate(preds_by_variant.items()):
        costs = [total_cost(y, (p >= t).astype(int), c_fn, c_fp) for t in GRID]
        ax.plot(GRID, costs, STYLE.get(label.split()[-1].strip("()"), "-"), color=COLORS[0], label=label)
        k = int(np.argmin(costs))
        ax.plot(GRID[k], costs[k], "o", color=COLORS[0], ms=6, mec="white", mew=2)
    ax.set(xlabel="Decision threshold", ylabel="Total cost")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, path)


def ablation_bars(df, path):
    """df: model, variant, pr_auc, pr_auc_lo, pr_auc_hi."""
    models = list(dict.fromkeys(df["model"]))
    variants = ["baseline", "+if", "+km", "+both"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        d = df[df["model"] == m].set_index("variant").loc[variants]
        x = np.arange(len(variants)) + i * w
        ax.bar(x, d["pr_auc"], w * 0.92, color=COLORS[i], label=m)
        ax.errorbar(x, d["pr_auc"], yerr=[d["pr_auc"] - d["pr_auc_lo"], d["pr_auc_hi"] - d["pr_auc"]],
                    fmt="none", ecolor="#555555", lw=1, capsize=2)
    ax.set_xticks(np.arange(len(variants)) + w * (len(models) - 1) / 2, variants)
    ax.set(ylabel="PR-AUC (test, 95% CI)")
    lo = max(0, (df["pr_auc_lo"].min()) - 0.05)
    ax.set_ylim(lo, min(1, df["pr_auc_hi"].max() + 0.03))
    ax.legend(fontsize=7, frameon=False)
    _save(fig, path)


def kmeans_k(df, path):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(df["k"], df["silhouette"], "-o", color=COLORS[0], ms=5)
    best = df.loc[df["silhouette"].idxmax()]
    ax.annotate(f"k={int(best.k)}", (best.k, best.silhouette), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set(xlabel="k (number of clusters)", ylabel="Silhouette score")
    _save(fig, path)
