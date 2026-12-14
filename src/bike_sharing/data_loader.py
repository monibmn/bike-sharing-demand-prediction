"""Download, validate, and load the hourly UCI bike-sharing data."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from .config import RAW_DATA_DIR, UCI_ARCHIVE_URL, UCI_DATASET_ID

REQUIRED_COLUMNS = {
    "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
    "casual", "registered", "cnt",
}


def _validate_and_sort(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw schema and return rows in chronological order."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The downloaded dataset is empty or is not a pandas DataFrame.")

    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    frame["dteday"] = pd.to_datetime(frame["dteday"], errors="coerce")
    frame["hr"] = pd.to_numeric(frame["hr"], errors="coerce")
    frame["cnt"] = pd.to_numeric(frame["cnt"], errors="coerce")

    if frame[["dteday", "hr", "cnt"]].isna().any().any():
        raise ValueError("Date, hour, and target columns must not contain missing values.")
    if not frame["hr"].between(0, 23).all():
        raise ValueError("Hour values must be between 0 and 23.")
    if (frame["cnt"] < 0).any():
        raise ValueError("The target column 'cnt' cannot contain negative values.")
    if frame.duplicated(subset=["dteday", "hr"]).any():
        raise ValueError("Duplicate date/hour observations were found.")

    return frame.sort_values(["dteday", "hr"], kind="stable").reset_index(drop=True)


def _fetch_with_ucimlrepo() -> pd.DataFrame:
    """Fetch dataset 275 using the official UCI Python client."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    original = getattr(dataset.data, "original", None)
    if original is not None:
        return original.copy()

    features = getattr(dataset.data, "features", None)
    targets = getattr(dataset.data, "targets", None)
    if features is None or targets is None:
        raise RuntimeError("The UCI client did not return usable data frames.")
    return pd.concat([features.copy(), targets.copy()], axis=1)


def _fetch_from_official_archive(timeout: int = 45) -> pd.DataFrame:
    """Fallback downloader for UCI's public ZIP archive."""
    with urlopen(UCI_ARCHIVE_URL, timeout=timeout) as response:
        payload = response.read()

    with ZipFile(BytesIO(payload)) as archive:
        hourly_files = [name for name in archive.namelist() if Path(name).name.lower() == "hour.csv"]
        if not hourly_files:
            raise RuntimeError("The UCI archive did not contain hour.csv.")
        with archive.open(hourly_files[0]) as csv_file:
            return pd.read_csv(csv_file)


def download_hourly_data() -> pd.DataFrame:
    """Fetch the data through ucimlrepo, with an official ZIP fallback."""
    errors: list[str] = []
    try:
        return _validate_and_sort(_fetch_with_ucimlrepo())
    except Exception as exc:  # noqa: BLE001 - fallback is intentional
        errors.append(f"ucimlrepo: {type(exc).__name__}: {exc}")

    try:
        return _validate_and_sort(_fetch_from_official_archive())
    except Exception as exc:  # noqa: BLE001 - report both failures
        errors.append(f"UCI ZIP download: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "Could not download the UCI Bike Sharing Dataset. Check your internet "
        "connection or manually place the official hour.csv in data/raw/.\n- "
        + "\n- ".join(errors)
    )


def load_hourly_data(
    data_path: str | Path | None = None,
    *,
    download_if_missing: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load hourly records from CSV, downloading them when needed.

    Parameters
    ----------
    data_path:
        CSV path. Defaults to ``data/raw/hour.csv`` in the project.
    download_if_missing:
        Download from UCI if the CSV does not exist.
    refresh:
        Force a fresh download and overwrite the local CSV.
    """
    path = Path(data_path) if data_path is not None else RAW_DATA_DIR / "hour.csv"
    if path.exists() and not refresh:
        return _validate_and_sort(pd.read_csv(path))

    if not download_if_missing:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download hour.csv from the UCI dataset page."
        )

    frame = download_hourly_data()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%d")
    return frame
