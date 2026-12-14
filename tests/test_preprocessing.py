from __future__ import annotations

import numpy as np

from bike_sharing.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    chronological_split,
    make_feature_matrix,
    prepare_xy,
)


def test_feature_engineering_excludes_leakage_columns(tiny_hourly_frame):
    X, y = prepare_xy(tiny_hourly_frame)
    forbidden = {"casual", "registered", "cnt", "instant"}
    assert forbidden.isdisjoint(X.columns)
    assert len(X) == len(y) == len(tiny_hourly_frame)
    assert set(CATEGORICAL_FEATURES + NUMERIC_FEATURES) == set(X.columns)


def test_cyclical_hour_features_wrap_around(tiny_hourly_frame):
    frame = tiny_hourly_frame.iloc[[0, 1]].copy()
    frame.loc[frame.index[0], "hr"] = 23
    frame.loc[frame.index[1], "hr"] = 0
    X = make_feature_matrix(frame)
    wraparound_distance = np.hypot(
        X.iloc[0]["hour_sin"] - X.iloc[1]["hour_sin"],
        X.iloc[0]["hour_cos"] - X.iloc[1]["hour_cos"],
    )
    opposite_hour_distance = np.hypot(
        X.iloc[0]["hour_sin"] - np.sin(2 * np.pi * 11 / 24),
        X.iloc[0]["hour_cos"] - np.cos(2 * np.pi * 11 / 24),
    )
    assert wraparound_distance < opposite_hour_distance


def test_chronological_split_keeps_later_rows_in_test(tiny_hourly_frame):
    X, y = prepare_xy(tiny_hourly_frame)
    X_train, X_test, y_train, y_test = chronological_split(X, y, test_size=0.4)
    assert list(X_train.index) == [0, 1, 2]
    assert list(X_test.index) == [3, 4]
    assert list(y_train.index) == [0, 1, 2]
    assert list(y_test.index) == [3, 4]
