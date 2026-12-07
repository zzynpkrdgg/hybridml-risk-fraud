"""Proje genelinde sabitler (tasarım belgesi §3, §6)."""
from pathlib import Path

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

COSTS = {"credit": {"fn": 5, "fp": 1}, "fraud": {"fn": "amount", "fp": 5}}
ANOMALY_PERCENTILE = 2  # kredi "olağandışı başvuru" uyarısı: eğitim skorlarının en anormal %2'si

CREDIT_TARGET = "SeriousDlqin2yrs"
FRAUD_TARGET = "Class"
CREDIT_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
FRAUD_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
