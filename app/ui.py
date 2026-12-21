"""Arayüz görünümü: kurumsal açık tema için CSS ve küçük HTML bileşenleri. Model mantığı içermez."""
from html import escape

NAVY = "#1F3A5F"

CSS = """
<style>
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {visibility: hidden; height: 0;}
[data-testid="stHeader"] {background: transparent; height: 0;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px;}
html, body, [class*="css"] {font-feature-settings: "tnum" 1;}
h1, h2, h3 {letter-spacing: -0.01em;}

.app-header {border-bottom: 1px solid #D9DEE5; padding: 0 0 14px 0; margin-bottom: 8px;}
.app-header .eyebrow {font-size: 0.72rem; font-weight: 600; color: #5B6B80;}
.app-header .title {font-size: 1.55rem; font-weight: 650; color: #1A2433; margin: 2px 0 2px 0;}
.app-header .sub {font-size: 0.9rem; color: #5B6B80;}

.section-title {font-size: 0.85rem; font-weight: 600;
                color: #5B6B80; margin: 18px 0 8px 0; padding-bottom: 6px; border-bottom: 1px solid #E6EAF0;}

[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid #D9DEE5;}
[data-testid="stTabs"] [data-baseweb="tab"] {padding: 10px 18px; font-weight: 550;}
[data-testid="stTabs"] [data-baseweb="tab"] p {font-size: 0.95rem;}

[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D9DEE5; border-left: 3px solid #1F3A5F;
                          border-radius: 4px; padding: 12px 16px;}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; font-weight: 600; color: #5B6B80;}
[data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 600; color: #1A2433;}

[data-testid="stForm"] {border: 1px solid #D9DEE5; border-radius: 4px; padding: 18px 20px; background: #FFFFFF;}
[data-testid="stSidebar"] {border-right: 1px solid #D9DEE5;}
[data-testid="stSidebar"] .side-title {font-size: 0.85rem; font-weight: 600; color: #5B6B80;}
.stButton > button, [data-testid="stFormSubmitButton"] > button {border-radius: 4px; font-weight: 600; padding: 0.45rem 1.4rem;}
[data-testid="stImageCaption"] {color: #5B6B80;}

.decision {border: 1px solid #D9DEE5; border-left: 3px solid #1F3A5F; border-radius: 4px; padding: 12px 16px; background: #FFFFFF;}
.decision.ok {border-left-color: #1E6B3A;} .decision.no {border-left-color: #A12A2A;}
.decision .row {display: flex; align-items: center; gap: 12px; margin-top: 6px;}
.decision .lbl {font-size: 0.85rem; font-weight: 600; color: #5B6B80;}
.badge {display: inline-block; padding: 2px 12px; border-radius: 3px; font-weight: 700;
        font-size: 1.15rem; letter-spacing: 0.06em; line-height: 1.6;}
.badge.ok {background: #E7F4EC; color: #1E6B3A; border: 1px solid #B9DEC6;}
.badge.no {background: #FBEAEA; color: #A12A2A; border: 1px solid #EBC1C1;}
.decision .note {font-size: 0.8rem; color: #5B6B80;}

.notice {border: 1px solid #E8D29A; border-left: 3px solid #B7862B; background: #FDF8EC; color: #5A4512;
         border-radius: 4px; padding: 10px 14px; margin-top: 14px; font-size: 0.9rem;}
.notice b {color: #4A380C;}
.section-title .meta {float: right; text-transform: none; letter-spacing: 0; font-weight: 500;}
.muted {color: #5B6B80; font-size: 0.85rem;}
</style>
"""

FIGURE_NAMES = {"roc": "ROC eğrisi", "pr": "Kesinlik-duyarlılık eğrisi", "cost_threshold": "Eşiğe göre toplam maliyet",
                "ablation": "Ablasyon: hibrit bileşenleri", "kmeans_k": "K-Means küme sayısı seçimi"}

METRIC_COLUMNS = {"model": "Model", "variant": "Varyant", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                  "precision": "Kesinlik", "recall": "Duyarlılık", "error_rate": "Hata oranı",
                  "total_cost": "Toplam maliyet"}

DIFF_COLUMNS = {"model": "Model", "metric": "Metrik", "diff": "Fark", "lo": "Alt sınır", "hi": "Üst sınır",
                "significant": "Anlamlı"}

ANOMALY_COLUMNS = {"group": "Grup", "n": "Başvuru sayısı", "default_rate": "Temerrüt oranı"}
ANOMALY_GROUPS = {"flagged": "Olağandışı işaretlenen", "not_flagged": "İşaretlenmeyen", "all": "Tümü"}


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
