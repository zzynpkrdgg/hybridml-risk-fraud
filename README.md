# hybridml-risk-fraud

Hibrit denetimsiz + denetimli makine öğrenmesi ile **kredi riski** ve **kart dolandırıcılığı (fraud)** tespiti.
Isolation Forest anomali skoru ve K-Means küme uzaklığı, 8 denetimli modele (Lojistik Regresyon, KNN, SVM,
Karar Ağacı, Random Forest, XGBoost, LightGBM, MLP) ek öznitelik olarak verilir; karar eşiği finansal
maliyete göre seçilir. Sonuçlar baseline modellerle bootstrap güven aralıklarıyla karşılaştırılır.

Tasarım: [`docs/plan/tasarim.md`](docs/plan/tasarim.md) · Plan: [`docs/plan/plan.md`](docs/plan/plan.md)

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri

`data/raw/` klasörüne koyun:

| Dosya | Kaynak |
|---|---|
| `cs-training.csv` | Kaggle, *Give Me Some Credit*: https://www.kaggle.com/c/GiveMeSomeCredit/data (hesap ve yarışma kurallarını kabul gerekir) |
| `creditcard.csv` | Kaggle, *Credit Card Fraud Detection*: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud . Dosya yoksa kod OpenML (id 1597) aynasından otomatik indirir. |

## Çalıştırma

```bash
pytest -q                                              # testler (~3 dk)
python -m src.run_experiments --dataset credit --quick # hızlı deneme (birkaç dk)
python -m src.run_experiments --dataset all            # tam deney (saatler sürebilir)
python -m streamlit run app/streamlit_app.py           # uygulama
```

> Komutları **`.venv` etkinken** çalıştırın. Windows'ta etkinleştirmeden: `.venv\Scripts\python -m streamlit run app/streamlit_app.py`.
> Genel Python ile açılırsa farklı pandas sürümü kayıtlı modelleri yükleyemez (`StringDtype` hatası).

Tam deney `models/`, `results/` (CSV + LaTeX tablolar) ve `figures/` (300 dpi PNG) üretir.
Uygulama yalnızca bu kayıtları okur; eğitim yapmaz.

## Yapı

```
config.py            sabitler (tohum, maliyetler, yollar, %2 anomali eşiği)
src/data.py          yükleme, tabakalı %60/%20/%20 bölme
src/preprocess.py    temizleme + ölçekleme (yalnızca eğitimle fit)
src/hybrid.py        HybridFeatureGenerator: IF skoru, K-Means uzaklık + küme
src/models.py        8 model, Optuna arama uzayları, Pipeline fabrikası
src/tune.py          Optuna (3 katlı CV, PR-AUC)
src/thresholds.py    F1 ve maliyet eşiği
src/evaluate.py      metrikler, bootstrap GA, eşleştirilmiş fark
src/run_experiments.py  tüm deney hattı
src/figures.py       makale şekilleri
app/                 Streamlit uygulaması
```
