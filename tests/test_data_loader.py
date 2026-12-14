from __future__ import annotations

from bike_sharing.data_loader import load_hourly_data


def test_loader_reads_local_csv_and_sorts_chronologically(tmp_path, tiny_hourly_frame):
    unsorted = tiny_hourly_frame.iloc[[3, 0, 4, 1, 2]].copy()
    csv_path = tmp_path / "hour.csv"
    unsorted.to_csv(csv_path, index=False)

    loaded = load_hourly_data(csv_path, download_if_missing=False)

    assert loaded["dteday"].is_monotonic_increasing
    assert len(loaded) == 5
    assert loaded.iloc[0]["hr"] == 0
    assert loaded["dteday"].dtype.kind == "M"
