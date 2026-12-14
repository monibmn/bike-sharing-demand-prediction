from __future__ import annotations

from bike_sharing.models import build_models
from bike_sharing.preprocessing import prepare_xy


def test_four_pipelines_are_defined_and_basic_pipelines_fit(tiny_hourly_frame):
    X, y = prepare_xy(tiny_hourly_frame)
    models = build_models()
    assert set(models) == {
        "linear_regression", "decision_tree", "random_forest", "gradient_boosting"
    }
    # Keep this test lightweight; the full-size benchmark runs via the CLI.
    for name in ("linear_regression", "decision_tree"):
        models[name].fit(X, y)
        assert len(models[name].predict(X)) == len(y)
