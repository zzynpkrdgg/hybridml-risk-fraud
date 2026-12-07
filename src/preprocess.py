"""Ön işleme dönüştürücüleri. Hepsi yalnızca eğitim verisiyle `fit` edilir (tasarım §6)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

DELINQ_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]


class CreditCleaner(BaseEstimator, TransformerMixin):
    """Gecikme sütunlarındaki 96/98 kodlarını eksik sayar, medyanla doldurur, %99'da kırpar."""

    def _codes_to_nan(self, X):
        X = pd.DataFrame(X, columns=config.CREDIT_FEATURES).astype(float).copy()
        X[DELINQ_COLS] = X[DELINQ_COLS].where(~X[DELINQ_COLS].isin([96, 98]))
        return X

    def fit(self, X, y=None):
        X = self._codes_to_nan(X)
        self.medians_ = X.median()
        self.upper_ = X.fillna(self.medians_).quantile(0.99)
        return self

    def transform(self, X):
        X = self._codes_to_nan(X).fillna(self.medians_)
        return X.clip(upper=self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(config.CREDIT_FEATURES)


class FraudCleaner(BaseEstimator, TransformerMixin):
    """`Amount` -> log1p, `Time` -> günün saati (0-23)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=config.FRAUD_FEATURES).astype(float).copy()
        X["Amount"] = np.log1p(X["Amount"])
        X["hour"] = (X["Time"] // 3600) % 24
        return X.drop(columns="Time")

    def get_feature_names_out(self, input_features=None):
        return np.array(config.FRAUD_FEATURES[1:] + ["hour"])


def build_preprocessor(dataset):
    cleaner = CreditCleaner() if dataset == "credit" else FraudCleaner()
    return Pipeline([("clean", cleaner), ("scale", StandardScaler())])


def mutual_info_ranking(X, y, random_state=config.RANDOM_STATE):
    """Ön işlenmiş öznitelikler için karşılıklı bilgi sıralaması (azalan)."""
    pre = build_preprocessor("credit" if list(X.columns) == config.CREDIT_FEATURES else "fraud")
    Xt = pre.fit_transform(X)
    names = pre.named_steps["clean"].get_feature_names_out()
    mi = mutual_info_classif(Xt, y, random_state=random_state)
    return pd.Series(mi, index=names, name="mutual_info").sort_values(ascending=False)
