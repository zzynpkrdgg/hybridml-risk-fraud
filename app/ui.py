"""Arayüz görünümü: kurumsal koyu tema için CSS ve küçük HTML bileşenleri. Model mantığı içermez."""
from html import escape
from pathlib import Path

import pandas as pd

ACCENT = "#4C8DD6"

CSS = """
<style>
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {visibility: hidden; height: 0;}
[data-testid="stHeader"] {background: transparent; height: 0;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px;}
html, body, [class*="css"] {font-feature-settings: "tnum" 1;}
h1, h2, h3 {letter-spacing: -0.01em;}

.app-header {border-bottom: 1px solid #263241; padding: 0 0 14px 0; margin-bottom: 8px;}
.app-header .eyebrow {font-size: 0.72rem; font-weight: 600; color: #8A97A8;}
.app-header .title {font-size: 1.55rem; font-weight: 650; color: #E6EBF2; margin: 2px 0 2px 0;}
.app-header .sub {font-size: 0.9rem; color: #8A97A8;}

.section-title {font-size: 0.85rem; font-weight: 600;
                color: #8A97A8; margin: 18px 0 8px 0; padding-bottom: 6px; border-bottom: 1px solid #1F2935;}

[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid #263241;}
[data-testid="stTabs"] [data-baseweb="tab"] {padding: 10px 18px; font-weight: 550;}
[data-testid="stTabs"] [data-baseweb="tab"] p {font-size: 0.95rem;}

[data-testid="stMetric"] {background: #141C27; border: 1px solid #263241; border-left: 3px solid #4C8DD6;
                          border-radius: 4px; padding: 12px 16px;}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; font-weight: 600; color: #8A97A8;}
[data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 600; color: #E6EBF2;}

[data-testid="stForm"] {border: 1px solid #263241; border-radius: 4px; padding: 18px 20px; background: #141C27;}
[data-testid="stSidebar"] {border-right: 1px solid #263241;}
[data-testid="stSidebar"] .side-title {font-size: 0.85rem; font-weight: 600; color: #8A97A8;}
.stButton > button, [data-testid="stFormSubmitButton"] > button {border-radius: 4px; font-weight: 600; padding: 0.45rem 1.4rem;}
[data-testid="stImage"] img {border-radius: 4px; border: 1px solid #263241;}
[data-testid="stImageCaption"] {color: #8A97A8;}

.decision {border: 1px solid #263241; border-left: 3px solid #4C8DD6; border-radius: 4px; padding: 12px 16px; background: #141C27;}
.decision.ok {border-left-color: #5CC98A;} .decision.no {border-left-color: #F08080;}
.decision .row {display: flex; align-items: center; gap: 12px; margin-top: 6px;}
.decision .lbl {font-size: 0.85rem; font-weight: 600; color: #8A97A8;}
.badge {display: inline-block; padding: 2px 12px; border-radius: 3px; font-weight: 700;
        font-size: 1.15rem; letter-spacing: 0.06em; line-height: 1.6;}
.badge.ok {background: #12301F; color: #5CC98A; border: 1px solid #1F5235;}
.badge.no {background: #3A1618; color: #F08080; border: 1px solid #6A2A2D;}
.decision .note {font-size: 0.8rem; color: #8A97A8;}

.notice {border: 1px solid #5C4A1F; border-left: 3px solid #D4A443; background: #241E10; color: #E8D7A8;
         border-radius: 4px; padding: 10px 14px; margin-top: 14px; font-size: 0.9rem;}
.notice b {color: #F3E3B5;}
.section-title .meta {float: right; text-transform: none; letter-spacing: 0; font-weight: 500;}
.muted {color: #8A97A8; font-size: 0.85rem;}
</style>
"""

PAPER_FIG_DIR = Path(__file__).resolve().parents[1] / "paper" / "sekiller"
PAPER_FIGURES = [
    ("pipeline_tr.png", "Şekil 1. İşlem hattı. Kesikli çerçeve içindeki adımlar yalnızca eğitim verisiyle öğrenilir. "
                        "Gri Isolation Forest ve K-Means kolu temel varyantta yer almaz."),
    ("pr_tr.png", "Şekil 2. Her veri setindeki en iyi üç modelin test kümesindeki kesinlik–duyarlılık eğrileri. "
                  "İşaretsiz çizgiler: temel; boş daireli çizgiler: hibrit."),
]

ABLATION_VARIANTS = {"baseline": "Temel", "+if": "+IF", "+km": "+K-Means", "+both": "+İkisi"}
MODEL_NAMES = {"logreg": "LR", "rf": "RF", "xgb": "XGB", "lgbm": "LGBM", "knn": "KNN", "svm": "SVM", "dtree": "DT",
               "mlp": "MLP"}

FIGURE_NAMES = {"roc": "ROC eğrisi", "pr": "Kesinlik-duyarlılık eğrisi", "cost_threshold": "Eşiğe göre toplam maliyet",
                "ablation": "Ablasyon: hibrit bileşenleri", "kmeans_k": "K-Means küme sayısı seçimi"}

METRIC_COLUMNS = {"model": "Model", "variant": "Varyant", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                  "precision": "Kesinlik", "recall": "Duyarlılık", "error_rate": "Hata oranı",
                  "total_cost": "Toplam maliyet"}

DIFF_COLUMNS = {"model": "Model", "metric": "Metrik", "diff": "Fark", "lo": "Alt sınır", "hi": "Üst sınır",
                "significant": "Anlamlı"}

ANOMALY_COLUMNS = {"group": "Grup", "n": "Başvuru sayısı", "default_rate": "Temerrüt oranı"}
ANOMALY_GROUPS = {"flagged": "Olağandışı işaretlenen", "not_flagged": "İşaretlenmeyen", "all": "Tümü"}


def ablation_table(abl):
    """results/ablation_*.csv -> makaledeki Tablo V düzeni (satır: model, sütun: varyant)."""
    order = list(dict.fromkeys(abl["model"]))
    t = abl.pivot(index="model", columns="variant", values="pr_auc").reindex(order)
    t = t[[v for v in ABLATION_VARIANTS if v in t.columns]].rename(columns=ABLATION_VARIANTS)
    t.index = [MODEL_NAMES.get(m, m) for m in t.index]
    return t.rename_axis("Model").rename_axis(columns=None).reset_index()


def table_height(n_rows):
    """Tabloyu kaydırma çubuğu olmadan tam göstermek için piksel yükseklik."""
    return 35 * (n_rows + 1) + 3


def header(title, subtitle, eyebrow="Karar destek sistemi"):
    return (f'<div class="app-header"><div class="eyebrow">{escape(eyebrow)}</div>'
            f'<div class="title">{escape(title)}</div><div class="sub">{escape(subtitle)}</div></div>')


def section(title, meta=None):
    extra = f'<span class="meta">{escape(meta)}</span>' if meta else ""
    return f'<div class="section-title">{escape(title)}{extra}</div>'


def decision_card(reject, threshold):
    cls, text = ("no", "RET") if reject else ("ok", "ONAY")
    return (f'<div class="decision {cls}"><div class="lbl">Karar</div><div class="row"><span class="badge {cls}">{text}</span>'
            f'<span class="note">Eşik {threshold:.2f}</span></div></div>')


def notice(title, body):
    return f'<div class="notice"><b>{escape(title)}</b> {escape(body)}</div>'
