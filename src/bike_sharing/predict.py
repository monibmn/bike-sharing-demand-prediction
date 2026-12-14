"""Predict hourly rentals from a CSV containing future calendar/weather inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import MODELS_DIR, OUTPUTS_DIR
from .preprocessing import make_feature_matrix
from .evaluate import non_negative_predictions


def predict_file(
    input_path: str | Path,
    *,
    model_path: str | Path = MODELS_DIR / "best_model.joblib",
    output_path: str | Path = OUTPUTS_DIR / "predictions.csv",
) -> pd.DataFrame:
    input_path = Path(input_path)
    model_path = Path(model_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV was not found: {input_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact was not found: {model_path}. Run the training command first."
        )

    raw = pd.read_csv(input_path)
    features = make_feature_matrix(raw)
    artifact = joblib.load(model_path)
    model = artifact["pipeline"] if isinstance(artifact, dict) else artifact
    predictions = non_negative_predictions(model.predict(features))

    result = raw.copy()
    result["predicted_cnt"] = predictions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict hourly bike rental demand from a CSV file.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with calendar and weather features")
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "best_model.joblib")
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "predictions.csv")
    args = parser.parse_args()
    result = predict_file(args.input, model_path=args.model, output_path=args.output)
    print(result[["predicted_cnt"]].to_string(index=False))
    print(f"Saved predictions to: {args.output}")


if __name__ == "__main__":
    main()
