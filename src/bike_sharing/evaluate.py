"""Regression metrics and model comparison helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def non_negative_predictions(predictions) -> np.ndarray:
    """Rental demand cannot be negative; clip impossible model outputs at zero."""
    return np.clip(np.asarray(predictions, dtype=float).reshape(-1), 0.0, None)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calculate MAE, RMSE, and R-squared on supplied predictions."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = non_negative_predictions(y_pred)
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have equal lengths.")
    if len(actual) == 0:
        raise ValueError("Metrics cannot be calculated for an empty test set.")
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def compare_models(
    fitted_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate fitted pipelines on the same chronological holdout set."""
    records = []
    predictions: dict[str, np.ndarray] = {}
    for name, model in fitted_models.items():
        predicted = non_negative_predictions(model.predict(X_test))
        predictions[name] = predicted
        records.append({"model": name, **regression_metrics(y_test, predicted)})

    metrics = pd.DataFrame.from_records(records).sort_values(
        "RMSE", ascending=True, kind="stable"
    ).reset_index(drop=True)
    return metrics, predictions
