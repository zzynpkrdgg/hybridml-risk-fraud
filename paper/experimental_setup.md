# Experimental Setup — makale için ham notlar

Tam deney koşusundan sonra `results/` altındaki değerlerle (seçilen k, en iyi parametreler) güncellenecek.

## Data
- Give Me Some Credit: 150,000 applicants, 10 features, target SeriousDlqin2yrs (~6.7% positive).
- ULB Credit Card Fraud: 284,807 transactions, Time, V1–V28 (PCA-anonymised), Amount; target Class (0.17% positive).
- Stratified split 60/20/20 (train/validation/test), seed 42. Test set used once.

## Preprocessing (fit on training data only)
- Credit: delinquency codes 96/98 treated as missing; median imputation (MonthlyIncome, NumberOfDependents, delinquency); upper clipping at the 99th percentile.
- Fraud: Amount → log1p; Time → hour of day ((Time // 3600) mod 24).
- StandardScaler. Mutual-information ranking reported (`results/mutual_info_*.csv`); all features kept.

## Hybrid features
- Isolation Forest (200 trees) `score_samples`.
- K-Means: distance to nearest centroid + one-hot cluster id; k ∈ [2,10] chosen by maximum silhouette (≤10,000-row sample) → k = **TBD after run** (`results/kmeans_k_*.csv`).
- Learned inside the sklearn Pipeline, so they are re-fitted within every CV fold (no leakage).

## Classifiers and imbalance handling
- LR, DT, RF, SVM: class_weight="balanced"; XGBoost: scale_pos_weight = neg/pos; LightGBM: is_unbalance.
- SVM, KNN, MLP: trained on a stratified subsample of ≤20,000 training rows keeping all positives (computational cost; KNN/MLP have no class weighting, subsampling also rebalances).

## Hyperparameter optimisation
- Optuna TPE (seed 42), 3-fold stratified CV, objective PR-AUC, 25 trials (10 for SVM/KNN/MLP), 600 s timeout per model/variant.
- Tuning on ≤50,000-row subsample of the training set (all positives kept), final fit on the full (or subsampled, see above) training set.
- Search spaces: see `src/models.py::suggest_params`. Best parameters per model are stored in `models/*.joblib` (`params`).

## Thresholds and cost
- F1-optimal and cost-optimal thresholds chosen on the validation set (grid 0.01–0.99).
- Cost = C_FN·FN + C_FP·FP. Credit: C_FN = 5, C_FP = 1. Fraud: C_FN = transaction amount, C_FP = 5.

## Evaluation
- Test metrics: F1, ROC-AUC, PR-AUC, precision, recall, error rate, total cost.
- 95% CIs from 1,000 bootstrap resamples (resamples with a single class skipped).
- Hybrid − baseline differences via paired bootstrap (same resamples for both models).
- Ablation on the two best hybrid models: baseline / +IF / +K-Means / +both, using the hybrid-tuned hyperparameters.

## Unusual-application signal (credit)
- Separate Isolation Forest on preprocessed credit training data; flag if score is below the 2nd percentile of training scores.
- Reported: default rate of flagged vs. non-flagged test applicants (`results/anomaly_flag_credit.csv`).
- Framing: anomaly detection from fraud detection carried over to credit risk as an additional signal; the two problems are not merged into one model.

## Limitations
- ULB features are anonymised, so feature-level interpretation is limited on the fraud side.
- Subsampling for SVM/KNN/MLP and tuning on a subsample trade some accuracy for runtime.
