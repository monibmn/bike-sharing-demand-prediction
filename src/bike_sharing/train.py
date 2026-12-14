"""Train four regressors using a chronological train/test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, TARGET_COLUMN, UCI_DATASET_URL
from .data_loader import load_hourly_data
from .evaluate import compare_models
from .models import build_models
from .preprocessing import chronological_split, prepare_xy
from .visualization import (
    generate_eda_plots,
    plot_actual_vs_predicted,
    plot_model_comparison,
)


def run_training(
    *,
    data_path: str | Path | None = None,
    test_size: float = 0.2,
    models_dir: str | Path = MODELS_DIR,
    outputs_dir: str | Path = OUTPUTS_DIR,
    refresh_data: bool = False,
    skip_eda: bool = False,
) -> pd.DataFrame:
    """Execute the complete reproducible training workflow."""
    models_dir = Path(models_dir)
    outputs_dir = Path(outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    data = load_hourly_data(data_path, refresh=refresh_data)
    X, y = prepare_xy(data)
    X_train, X_test, y_train, y_test = chronological_split(X, y, test_size=test_size)

    if not skip_eda:
        eda_paths = generate_eda_plots(data, outputs_dir)
        print(f"Created {len(eda_paths)} EDA plots in: {outputs_dir}")

    models = build_models(random_state=RANDOM_STATE)
    for name, model in models.items():
        print(f"Training {name} ...")
        model.fit(X_train, y_train)

    metrics, predictions = compare_models(models, X_test, y_test)
    metrics_path = outputs_dir / "model_comparison.csv"
    metrics.to_csv(metrics_path, index=False)

    best_name = str(metrics.iloc[0]["model"])
    best_model = models[best_name]
    best_prediction = predictions[best_name]

    # Persist all fitted candidates for reproducibility and comparison.
    split_index = len(X_train)
    train_end = str(data.iloc[split_index - 1]["dteday"].date())
    test_start = str(data.iloc[split_index]["dteday"].date())
    common_metadata = {
        "target": TARGET_COLUMN,
        "feature_columns": list(X.columns),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": float(test_size),
        "train_end_date": train_end,
        "test_start_date": test_start,
        "random_state": RANDOM_STATE,
        "data_source": UCI_DATASET_URL,
    }
    for name, model in models.items():
        artifact = {"model_name": name, "pipeline": model, **common_metadata}
        joblib.dump(artifact, models_dir / f"{name}.joblib", compress=3)

    best_artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "best_metrics": metrics.iloc[0].to_dict(),
        **common_metadata,
    }
    joblib.dump(best_artifact, models_dir / "best_model.joblib", compress=3)

    prediction_frame = data.loc[X_test.index, ["dteday", "hr"]].copy()
    prediction_frame["actual_cnt"] = y_test.to_numpy()
    prediction_frame["predicted_cnt"] = best_prediction
    prediction_frame.to_csv(outputs_dir / "test_predictions.csv", index=False)

    plot_model_comparison(metrics, outputs_dir / "model_comparison.png")
    plot_actual_vs_predicted(
        y_test,
        best_prediction,
        outputs_dir / "actual_vs_predicted.png",
        title=f"Actual vs Predicted — {best_name}",
    )

    summary = {
        "dataset_rows": int(len(data)),
        "feature_count_after_engineering": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_end_date": train_end,
        "test_start_date": test_start,
        "best_model": best_name,
        "metrics": metrics.to_dict(orient="records"),
        "leakage_columns_excluded": ["instant", "casual", "registered", "cnt"],
    }
    (outputs_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nModel comparison (chronological holdout):")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model: {best_name}")
    print(f"Saved best model: {models_dir / 'best_model.joblib'}")
    print(f"Saved evaluation artifacts: {outputs_dir}")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train bike-sharing demand regression models.")
    parser.add_argument("--data-path", type=Path, default=None, help="Optional path to hour.csv")
    parser.add_argument("--test-size", type=float, default=0.2, help="Future holdout fraction (default: 0.2)")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--refresh-data", action="store_true", help="Download the dataset again")
    parser.add_argument("--skip-eda", action="store_true", help="Skip creation of EDA plots")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_training(
        data_path=args.data_path,
        test_size=args.test_size,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        refresh_data=args.refresh_data,
        skip_eda=args.skip_eda,
    )


if __name__ == "__main__":
    main()
