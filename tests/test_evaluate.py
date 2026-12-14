from __future__ import annotations

import numpy as np
import pytest

from bike_sharing.evaluate import non_negative_predictions, regression_metrics


def test_regression_metrics_are_finite():
    metrics = regression_metrics([10, 20, 30], [12, 18, 30])
    assert metrics["MAE"] == pytest.approx(4 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(8 / 3))
    assert metrics["R2"] <= 1.0


def test_predictions_are_clipped_at_zero():
    result = non_negative_predictions([-3, 0, 4])
    assert result.tolist() == [0.0, 0.0, 4.0]
