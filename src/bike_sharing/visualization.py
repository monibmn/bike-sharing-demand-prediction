"""Generate EDA and model-evaluation charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_eda_plots(frame: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Write five exploratory plots and return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    hourly = frame.groupby("hr", as_index=False)["cnt"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=hourly, x="hr", y="cnt", marker="o", ax=ax)
    ax.set(title="Average Bike Rentals by Hour", xlabel="Hour of Day", ylabel="Average Rentals")
    path = output_dir / "eda_hourly_demand.png"
    _save_figure(fig, path); saved.append(path)

    monthly = frame.groupby("mnth", as_index=False)["cnt"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=monthly, x="mnth", y="cnt", color="steelblue", ax=ax)
    ax.set(title="Average Bike Rentals by Month", xlabel="Month", ylabel="Average Rentals")
    path = output_dir / "eda_monthly_demand.png"
    _save_figure(fig, path); saved.append(path)

    daily = frame.assign(date=pd.to_datetime(frame["dteday"])).groupby("date")["cnt"].sum()
    daily_rolling = daily.rolling(window=7, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily.index, daily.values, alpha=0.25, label="Daily total")
    ax.plot(daily_rolling.index, daily_rolling.values, linewidth=2, label="7-day rolling mean")
    ax.set(title="Daily Rental Demand Over Time", xlabel="Date", ylabel="Total Rentals")
    ax.legend()
    path = output_dir / "eda_daily_trend.png"
    _save_figure(fig, path); saved.append(path)

    weather = frame.groupby("weathersit", as_index=False)["cnt"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=weather, x="weathersit", y="cnt", color="slateblue", ax=ax)
    ax.set(title="Average Rentals by Weather Situation", xlabel="Weather Situation", ylabel="Average Rentals")
    path = output_dir / "eda_weather_demand.png"
    _save_figure(fig, path); saved.append(path)

    numeric = frame[["temp", "atemp", "hum", "windspeed", "hr", "weekday", "mnth", "cnt"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix of Selected Numeric Variables")
    path = output_dir / "eda_correlation_heatmap.png"
    _save_figure(fig, path); saved.append(path)

    return saved


def plot_model_comparison(metrics: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=metrics, x="model", y="RMSE", color="cornflowerblue", ax=ax)
    ax.set(title="Model Comparison — RMSE (lower is better)", xlabel="Model", ylabel="RMSE")
    ax.tick_params(axis="x", rotation=15)
    _save_figure(fig, output_path)
    return output_path


def plot_actual_vs_predicted(
    y_true, y_pred, output_path: str | Path, title: str = "Actual vs Predicted Rentals"
) -> Path:
    output_path = Path(output_path)
    actual = pd.Series(y_true).to_numpy()
    predicted = pd.Series(y_pred).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 7))
    sns.scatterplot(x=actual, y=predicted, alpha=0.35, s=22, ax=ax)
    lower = min(float(actual.min()), float(predicted.min()))
    upper = max(float(actual.max()), float(predicted.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", linewidth=1.5)
    ax.set(title=title, xlabel="Actual Rentals", ylabel="Predicted Rentals")
    _save_figure(fig, output_path)
    return output_path
