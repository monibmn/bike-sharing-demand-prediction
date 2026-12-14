from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def tiny_hourly_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dteday": ["2011-01-01", "2011-01-01", "2011-01-01", "2011-01-02", "2011-01-02"],
            "season": [1, 1, 1, 1, 1],
            "yr": [0, 0, 0, 0, 0],
            "mnth": [1, 1, 1, 1, 1],
            "hr": [0, 1, 2, 0, 1],
            "holiday": [0, 0, 0, 0, 0],
            "weekday": [6, 6, 6, 0, 0],
            "workingday": [0, 0, 0, 0, 0],
            "weathersit": [1, 1, 2, 1, 1],
            "temp": [0.24, 0.22, 0.22, 0.20, 0.21],
            "atemp": [0.28, 0.27, 0.27, 0.25, 0.26],
            "hum": [0.80, 0.75, 0.70, 0.82, 0.78],
            "windspeed": [0.10, 0.12, 0.09, 0.11, 0.10],
            "casual": [3, 5, 2, 1, 2],
            "registered": [13, 35, 30, 7, 18],
            "cnt": [16, 40, 32, 8, 20],
        }
    )
