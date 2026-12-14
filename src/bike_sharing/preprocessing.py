"""Leakage-safe feature engineering and chronological splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET_COLUMN

RAW_FEATURE_COLUMNS = [
    "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
]

CATEGORICAL_FEATURES = ["season", "yr", "holiday", "workingday", "weathersit"]
NUMERIC_FEATURES = [
    "temp", "atemp", "hum", "windspeed",
    "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos",
    "month_sin", "month_cos",
    "day_of_year_sin", "day_of_year_cos",
]


def make_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Build model features without target-derived or identifier columns.

    ``casual`` and ``registered`` are intentionally excluded because their
    sum is exactly ``cnt``. Raw date/hour fields are converted to cyclical
    representations to preserve periodic relationships.
    """
    missing = sorted(set(RAW_FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Input data is missing feature columns: {missing}")

    features = frame[RAW_FEATURE_COLUMNS].copy()
    dates = pd.to_datetime(features.pop("dteday"), errors="coerce")
    if dates.isna().any():
        raise ValueError("The dteday column contains invalid dates.")

    hour = pd.to_numeric(features.pop("hr"), errors="coerce")
    weekday = pd.to_numeric(features.pop("weekday"), errors="coerce")
    month = pd.to_numeric(features.pop("mnth"), errors="coerce")
    if hour.isna().any() or weekday.isna().any() or month.isna().any():
        raise ValueError("Hour, weekday, and month must be numeric.")

    features["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)
    features["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    features["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)
    day_of_year = dates.dt.dayofyear
    features["day_of_year_sin"] = np.sin(2 * np.pi * (day_of_year - 1) / 365.25)
    features["day_of_year_cos"] = np.cos(2 * np.pi * (day_of_year - 1) / 365.25)

    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("string").fillna("unknown")

    for column in ["temp", "atemp", "hum", "windspeed"]:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    return features[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


def prepare_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return engineered features and the rental-count target."""
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing.")
    X = make_feature_matrix(frame)
    y = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    if y.isna().any():
        raise ValueError("Target values contain missing or non-numeric entries.")
    y = y.astype(float).rename(TARGET_COLUMN)
    return X, y


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the already time-sorted data without shuffling.

    The final ``test_size`` fraction is kept as the future holdout set.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be greater than 0 and less than 1.")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows.")
    if len(X) < 3:
        raise ValueError("At least three observations are required for a time split.")

    n_test = max(1, int(np.ceil(len(X) * test_size)))
    split_at = len(X) - n_test
    if split_at < 1:
        raise ValueError("The training partition would be empty.")

    return (
        X.iloc[:split_at].copy(),
        X.iloc[split_at:].copy(),
        y.iloc[:split_at].copy(),
        y.iloc[split_at:].copy(),
    )
