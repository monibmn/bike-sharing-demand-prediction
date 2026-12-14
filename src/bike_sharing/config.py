"""Project paths and dataset configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

UCI_DATASET_ID = 275
UCI_DATASET_URL = "https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset"
UCI_ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
TARGET_COLUMN = "cnt"
RANDOM_STATE = 42
