# Hibrit Kredi Riski ve Fraud Tespiti — Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** İki finansal veri setinde (Give Me Some Credit, ULB Fraud) baseline ve hibrit (IF + K-Means öznitelikli) 8 sınıflandırıcıyı eğitip karşılaştıran deney hattı, Streamlit karar destek uygulaması ve IEEE makalesi için tablo/şekiller.

**Architecture:** `src/` altındaki modüller veriyi yükler, sklearn Pipeline (temizleme → ölçekleme → hibrit öznitelik → model) kurar, Optuna ile ayarlar, eşik seçer, metrikleri bootstrap ile raporlar ve her şeyi `results/`, `models/`, `figures/` altına yazar. `app/` sadece bu kayıtlı dosyaları okur, eğitim yapmaz.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn, xgboost, lightgbm, optuna, streamlit, matplotlib, joblib, pytest.

**Spec:** `/mnt/project-files/docs/2026-12-07-hibrit-kredi-fraud-tasarim.md`

## Global Constraints
- `RANDOM_STATE = 42` her yerde.
- Bölme: tabakalı %60 eğitim / %20 doğrulama / %20 test; test seti yalnızca son değerlendirmede.
- Her `fit` (cleaner, scaler, IF, K-Means, model) yalnızca eğitim verisiyle; hepsi tek Pipeline içinde.
- Modeller: `logreg, knn, svm, dtree, rf, xgb, lgbm, mlp` (8). Varyantlar: `baseline, hybrid`.
- Metrikler: F1, ROC-AUC, PR-AUC, Precision, Recall, ErrorRate, TotalCost. Accuracy tek başına raporlanmaz.
- Maliyet: kredi C_FN=5, C_FP=1; fraud C_FN=işlem tutarı (`Amount`), C_FP=5.
- Optuna: tabakalı 3 katlı CV, amaç PR-AUC, varsayılan `n_trials=25`, svm/knn/mlp için 10; `timeout=600` sn.
- SVM ve KNN: eğitimde en fazla 20.000 satırlık tabakalı alt örneklem, tüm pozitifler korunur.
- Bootstrap: 1000 tekrar, %95 GA.
- Ham veri: `data/raw/cs-training.csv` (Kaggle, kullanıcı indirir), `data/raw/creditcard.csv` (Kaggle veya `fetch_openml(data_id=1597)`).

## Review Focus
1. Kredi formunda gelir/bakmakla yükümlü sayısı boş bırakılır → tahmin yine üretilir (medyan doldurma). Test: Task 2.
2. Yüklenen CSV'de eksik sütun → hangi sütunların eksik olduğunu söyleyen anlaşılır hata; fazla sütunlar yok sayılır, sıra önemsiz. Test: Task 7.
3. Hibrit öznitelikler test verisine `transform` edilirken fit durumu değişmez (sızıntı yok). Test: Task 3.
4. Bootstrap örnekleminde tek sınıf kalırsa (fraud'da olası) → o örneklem atlanır, hata vermez. Test: Task 5.
5. Uygulama açıldığında `models/` veya `results/` boşsa → "önce deneyleri çalıştırın" mesajı, çökme yok. Test: Task 7.

---

### Task 1: Proje iskeleti, yapılandırma, veri yükleme ve bölme

**Files:**
- Create: `requirements.txt`, `config.py`, `src/__init__.py`, `src/data.py`, `tests/conftest.py`, `tests/test_data.py`, `.gitignore` (`data/raw/`, `models/`)

**Interfaces:**
- Produces:
  - `config.py`: `RANDOM_STATE`, `RAW_DIR`, `MODELS_DIR`, `RESULTS_DIR`, `FIGURES_DIR`, `COSTS = {"credit": {"fn": 5, "fp": 1}, "fraud": {"fn": "amount", "fp": 5}}`, `CREDIT_FEATURES` (10 sütun adı), `FRAUD_FEATURES` (`Time, V1..V28, Amount`).
  - `load_credit(path=None) -> tuple[pd.DataFrame, pd.Series]` (indeks sütununu at, hedef `SeriousDlqin2yrs`)
  - `load_fraud(path=None) -> tuple[pd.DataFrame, pd.Series]` (hedef `Class`; dosya yoksa `fetch_openml(data_id=1597, as_frame=True)`)
  - `split_data(X, y) -> dict[str, tuple[pd.DataFrame, pd.Series]]` anahtarlar `"train","val","test"`
  - `tests/conftest.py` fixture'ları: `credit_df` (500 satır sentetik, ~%10 pozitif, bazı NaN), `fraud_df` (2000 satır sentetik, ~%2 pozitif).

- [ ] **Step 1: Failing tests:** `test_split_proportions` (oranlar 0.6/0.2/0.2 ±0.01), `test_split_stratified` (her parçada pozitif oranı genel orana ±0.02), `test_split_disjoint` (indeks kesişimi boş), `test_load_credit_columns` (tmp CSV ile; `X.columns == CREDIT_FEATURES`, `y.name == "SeriousDlqin2yrs"`).
- [ ] **Step 2:** `pytest tests/test_data.py -v` → FAIL (import hatası)
- [ ] **Step 3:** `src/data.py` ve `config.py`'yi yaz; `split_data` iki aşamalı `train_test_split(stratify=y)` ile.
- [ ] **Step 4:** `pytest tests/test_data.py -v` → PASS
- [ ] **Step 5:** `git init` (ilk görevse), commit `feat: proje iskeleti ve veri yükleme`

### Task 2: Ön işleme

**Files:** Create `src/preprocess.py`, `tests/test_preprocess.py`

**Interfaces:**
- Consumes: `CREDIT_FEATURES`, `FRAUD_FEATURES`
- Produces:
  - `CreditCleaner(BaseEstimator, TransformerMixin)`: `fit` eğitimdeki medyanları ve %99 persentilleri öğrenir; `transform` gecikme sütunlarındaki 96/98'i NaN yapar, medyanla doldurur, %99'da kırpar. DataFrame döner.
  - `FraudCleaner`: `Amount` → `log1p`, `Time` → `hour = (Time // 3600) % 24`, `Time` düşer.
  - `build_preprocessor(dataset: Literal["credit","fraud"]) -> Pipeline` (cleaner + `StandardScaler`)
  - `mutual_info_ranking(X, y) -> pd.Series` (azalan sıralı, makale tablosu için)

- [ ] **Step 1: Failing tests:** `test_credit_cleaner_no_nan_after_transform`, `test_credit_cleaner_96_98_replaced` (98 değeri çıktıda eğitim medyanı/kırpılmış değer olur, 98 kalmaz), `test_credit_cleaner_single_row_with_missing_income` (Review Focus 1: tek satır, `MonthlyIncome=NaN` → çıktı sonlu), `test_fraud_cleaner_hour_range` (0–23), `test_preprocessor_fit_uses_train_only` (fit sonrası val ile transform medyanı değiştirmez).
- [ ] **Step 2:** `pytest tests/test_preprocess.py -v` → FAIL
- [ ] **Step 3:** Uygula.
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** commit `feat: ön işleme dönüştürücüleri`

### Task 3: Hibrit öznitelik üretici

**Files:** Create `src/hybrid.py`, `tests/test_hybrid.py`

**Interfaces:**
- Produces:
  - `HybridFeatureGenerator(use_iforest=True, use_kmeans=True, n_clusters=4, random_state=42)`: `fit(X)` IF ve K-Means'i öğrenir; `transform(X) -> np.ndarray` = orijinal sütunlar + `if_score` + `km_dist` + `n_clusters` adet one-hot küme sütunu. `get_feature_names_out()` destekler. İkisi de False ise X'i aynen döndürür.
  - `choose_k(X, k_range=range(2, 11)) -> pd.DataFrame` sütunlar `k, inertia, silhouette` (silhouette için en fazla 10.000 satır örnekle).

- [ ] **Step 1: Failing tests:** `test_output_width` (her bayrak kombinasyonu için beklenen sütun sayısı: +0, +1, +1+k, +2+k), `test_transform_does_not_refit` (Review Focus 3: fit sonrası `cluster_centers_` ve IF `offset_` kopyalanır, farklı veriyle `transform` sonrası eşit kalır), `test_outlier_gets_lower_if_score` (uzak bir nokta merkezdeki noktadan düşük `if_score` alır), `test_choose_k_columns`.
- [ ] **Step 2:** → FAIL
- [ ] **Step 3:** Uygula.
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** commit `feat: hibrit öznitelik üretici`

### Task 4: Modeller, pipeline fabrikası ve Optuna ayarlama

**Files:** Create `src/models.py`, `src/tune.py`, `tests/test_models.py`

**Interfaces:**
- Consumes: `build_preprocessor`, `HybridFeatureGenerator`
- Produces:
  - `MODEL_NAMES: list[str]` (Global Constraints'teki 8 ad)
  - `build_model(name: str, params: dict, pos_weight: float) -> estimator` — logreg/svm/dtree/rf: `class_weight="balanced"`; xgb: `scale_pos_weight=pos_weight`; lgbm: `is_unbalance=True`; svm: `SVC(probability=True)`; knn ve mlp ağırlıksız.
  - `suggest_params(name: str, trial: optuna.Trial) -> dict` (arama uzayları builder kararı; makaleye yazılır)
  - `make_pipeline(dataset, model_name, variant, params, n_clusters=4) -> Pipeline` adımlar `prep`, `hybrid` (baseline'da iki bayrak False), `clf`. KNN ve MLP için `imblearn` kullanılmaz; alt örnekleme `run_experiments`'te yapılır.
  - `subsample(X, y, max_rows=20000, random_state=42) -> (X, y)` tüm pozitifleri korur.
  - `tune(dataset, model_name, variant, X, y, n_trials, timeout) -> dict` en iyi parametreler (StratifiedKFold(3), `average_precision`).

- [ ] **Step 1: Failing tests:** `test_all_models_fit_predict_proba` (parametrize 8 model × 2 varyant, `fraud_df` üzerinde varsayılan parametrelerle; `predict_proba` şekli `(n,2)`, değerler [0,1]), `test_subsample_keeps_all_positives`, `test_subsample_max_rows`, `test_tune_returns_dict` (logreg, `n_trials=2`).
- [ ] **Step 2:** → FAIL
- [ ] **Step 3:** Uygula.
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** commit `feat: model fabrikası ve optuna ayarlama`

### Task 5: Eşik seçimi, metrikler ve bootstrap

**Files:** Create `src/thresholds.py`, `src/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `total_cost(y, pred, c_fn, c_fp) -> float` — `c_fn` skaler veya örnek başına dizi (fraud'da `Amount`, log dönüşümünden **önceki** ham değer).
  - `f1_threshold(y, proba) -> float`, `cost_threshold(y, proba, c_fn, c_fp) -> float` (0.01–0.99 arası 99 adım).
  - `compute_metrics(y, proba, thr, c_fn, c_fp) -> dict` anahtarlar `f1, roc_auc, pr_auc, precision, recall, error_rate, total_cost`.
  - `bootstrap_ci(y, proba, thr, metric: str, n=1000, c_fn=..., c_fp=...) -> tuple[float, float, float]` (ortalama, alt, üst).
  - `paired_bootstrap_diff(y, proba_a, proba_b, thr_a, thr_b, metric, n=1000) -> tuple[float, float, float]` (b − a).

- [ ] **Step 1: Failing tests:** `test_total_cost_scalar` (y=[1,0,1], pred=[0,1,1], c_fn=5, c_fp=1 → 6), `test_total_cost_per_sample` (c_fn=[10,0,30] → FN maliyeti 10 + FP 1 = 11), `test_cost_threshold_prefers_low_threshold_when_fn_expensive` (c_fn=100, c_fp=1 → eşik < f1 eşiği), `test_error_rate_equals_1_minus_accuracy`, `test_bootstrap_skips_single_class_samples` (Review Focus 4: 200 negatif + 1 pozitif, hata vermez, GA sonlu), `test_paired_diff_zero_for_identical`.
- [ ] **Step 2:** → FAIL
- [ ] **Step 3:** Uygula.
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** commit `feat: eşik, metrik ve bootstrap`

### Task 6: Deney koşucusu ve şekiller

**Files:** Create `src/run_experiments.py`, `src/figures.py`, `tests/test_run_experiments.py`

**Interfaces:**
- Consumes: Task 1–5'teki tüm fonksiyonlar.
- Produces (diskte):
  - `models/{dataset}_{model}_{variant}.joblib` → `{"pipeline": Pipeline, "thr_f1": float, "thr_cost": float}`
  - `results/metrics_{dataset}.csv` sütunlar `model, variant, threshold_type, <7 metrik>, <her metrik için _lo, _hi>`
  - `results/diff_{dataset}.csv` (hibrit − baseline, eşleştirilmiş bootstrap)
  - `results/ablation_{dataset}.csv` (en iyi 2 model × `baseline, +if, +km, +both`)
  - `results/kmeans_k_{dataset}.csv`, `results/mutual_info_{dataset}.csv`
  - `models/credit_anomaly.joblib` → `{"pipeline": Pipeline(prep, IsolationForest), "threshold": float}`; `threshold` = eğitim verisi `score_samples` değerlerinin 2. persentili (`ANOMALY_PERCENTILE = 2`, `config.py`'de). Skor bu eşiğin altındaysa olağandışı.
  - `results/anomaly_flag_credit.csv` sütunlar `group, n, default_rate` (`flagged`, `not_flagged`, `all`; test seti) — makaledeki "işaretlenen başvuruların temerrüt oranı" için.
  - `results/test_predictions_{dataset}.parquet` (en iyi modellerin test olasılıkları; uygulama ve şekiller için)
  - `results/*.tex` (ana tablolar, `DataFrame.to_latex`)
  - `figures/{roc,pr,cost_threshold,ablation,kmeans_k}_{dataset}.png` (300 dpi)
- CLI: `python -m src.run_experiments --dataset {credit,fraud,all} [--quick]` — `--quick`: `n_trials=2`, bootstrap `n=50`, veri 5000 satıra alt örneklenir.
- Akış: choose_k → K-Means `k` = en yüksek siluet → `svm`, `knn`, `mlp` için eğitim verisi `subsample` ile küçültülür → her model/varyant için tune (train) → train'de yeniden eğit → val'de eşikler → test'te metrik + bootstrap → kaydet. "En iyi" = val PR-AUC.

- [ ] **Step 1: Failing tests:** `test_quick_run_creates_outputs` (`conftest` sentetik verileri tmp `RAW_DIR`'e yazar, `--quick` ile `credit` çalıştırır; `metrics_credit.csv` 8×2×2=32 satır, en az bir `.joblib` ve `roc_credit.png` var), `test_credit_anomaly_threshold_flags_about_2_percent` (quick çıktısında eğitim verisinin %1–3'ü eşiğin altında; `anomaly_flag_credit.csv` 3 satır).
- [ ] **Step 2:** → FAIL
- [ ] **Step 3:** Uygula. Şekiller için önce `dataviz` skill'ini oku.
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** Gerçek veriyle tam koşu: `python -m src.run_experiments --dataset all` (uzun sürer; arka planda). Beklenen: tüm dosyalar oluşur; ULB'de en iyi PR-AUC ≥ 0.75 civarı olmalı (literatür). Değilse sızıntı/ön işleme kontrol edilir.
- [ ] **Step 6:** commit `feat: deney koşucusu ve şekiller` (`results/` ve `figures/` commit edilir, `models/` edilmez)

### Task 7: Streamlit uygulaması

**Files:** Create `app/streamlit_app.py`, `app/helpers.py`, `tests/test_app_helpers.py`

**Interfaces:**
- Consumes: `models/*.joblib`, `results/*`, `CREDIT_FEATURES`, `FRAUD_FEATURES`, `compute_metrics`.
- Produces:
  - `load_artifacts(dataset) -> dict | None` (dosya yoksa `None`)
  - `validate_upload(df, required: list[str]) -> pd.DataFrame` — eksik sütunda `ValueError("Eksik sütunlar: ...")`; fazlaları atar, sırayı düzeltir.
  - `score(pipeline, X) -> pd.DataFrame` sütunlar `proba, if_score` (hibrit adımdan; baseline'da `if_score` NaN).
  - `is_unusual(anomaly_artifact: dict, X: pd.DataFrame) -> np.ndarray[bool]` — `score_samples < threshold`. Kredi sekmesinde True ise risk sonucunun yanında `st.warning("⚠ Olağandışı başvuru: Bu başvuru eğitimdeki başvuruların %98'inden daha sıra dışı. Kredi kararı değişmedi; manuel inceleme önerilir.")`. `credit_anomaly.joblib` yoksa uyarı alanı gösterilmez, sekme çalışmaya devam eder.
  - Sekmeler: **Kredi Başvurusu** (10 alanlı form, gelir/bakmakla yükümlü boş bırakılabilir, yaş 18–110; risk olasılığı, ONAY/RET, anomali skoru, F1 ve maliyet eşiği işaretli kaydırıcı), **İşlem Analizi** (test setinden seçim veya CSV yükleme → olasılık, IF skoru, eşik üstü işlemler tablosu), **Model Karşılaştırma** (metrik tablosu, `figures/` görselleri). Kenar çubuğu: veri seti başına model/varyant seçimi, varsayılan en iyi hibrit.
  - Artefakt yoksa her sekmede `st.warning("Önce deneyleri çalıştırın: python -m src.run_experiments")`.

- [ ] **Step 1: Failing tests:** `test_validate_upload_missing_columns_message` (Review Focus 2: mesajda eksik sütun adları), `test_validate_upload_reorders_and_drops_extra`, `test_load_artifacts_missing_returns_none` (Review Focus 5), `test_score_columns` (Task 6 quick çıktısıyla), `test_is_unusual_extreme_applicant` (Task 6 quick artefaktıyla: tüm öznitelikleri eğitim maksimumunun 10 katı olan satır True, eğitim medyanlarından oluşan satır False).
- [ ] **Step 2:** → FAIL
- [ ] **Step 3:** Uygula.
- [ ] **Step 4:** → PASS; ardından `streamlit run app/streamlit_app.py` ile üç sekme elle denenir, makale için ekran görüntüleri `figures/app_*.png` olarak alınır.
- [ ] **Step 5:** commit `feat: streamlit karar destek uygulaması`

### Task 8: README ve makale girdileri

**Files:** Create `README.md`, `paper/experimental_setup.md`

- [ ] **Step 1:** README: kurulum, veri indirme (Kaggle linkleri), `--quick` ve tam koşu, uygulamayı başlatma.
- [ ] **Step 2:** `paper/experimental_setup.md`: builder kararlarının tam listesi (Optuna arama uzayları, seçilen `k`, alt örneklem boyutu, `Time` dönüşümü, en iyi parametreler) — makalenin Experimental Setup bölümünün ham hali.
- [ ] **Step 3:** `pytest -q` → tümü PASS
- [ ] **Step 4:** commit `docs: readme ve deney kurulumu notları`

> Makale yazımı (IEEE şablonu, 17–20 Aralık) ayrı bir plan olarak, kullanıcı şablonu paylaştıktan sonra yazılır.
