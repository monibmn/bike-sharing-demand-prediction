# Bike Sharing Demand Prediction

A reproducible machine learning project for forecasting hourly bike rental demand using calendar, seasonal, and weather information from the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).

The goal is to estimate the number of bike rentals (`cnt`) for each hour. The project demonstrates an end-to-end regression workflow: data acquisition, exploratory data analysis, feature engineering, time-aware validation, model comparison, evaluation, and model persistence.

## Project highlights

- Downloads the public UCI dataset programmatically.
- Uses the hourly dataset (`hour.csv`) for hourly demand prediction.
- Performs exploratory analysis and saves visualizations.
- Engineers calendar and cyclical time features.
- Excludes `casual` and `registered` to prevent target leakage.
- Uses a chronological train/test split rather than random shuffling.
- Compares four regression algorithms:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
  - Gradient Boosting Regressor
- Reports MAE, RMSE, and R².
- Saves trained models and evaluation outputs.
- Includes tests and a GitHub Actions workflow.

## Dataset

**Source:** UCI Machine Learning Repository — [Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)  
**License:** CC BY 4.0 (see the dataset page for attribution and license terms).  
**Period:** 2011–2012.  
**Task:** Regression.  
**Target:** `cnt`, the total number of bike rentals in an hour.

The repository downloads the dataset when the training pipeline is run. The dataset files are not committed to Git.

### Important: target leakage prevention

The source data contains `casual` and `registered`, whose sum is the target `cnt`:

`casual + registered = cnt`

These columns are therefore excluded from model features. Including them would expose the answer to the model and produce misleading evaluation scores.

## Repository structure

```text
bike-sharing-demand-prediction/
├── data/                   # Downloaded data (not committed)
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   └── bike_sharing/
│       ├── __init__.py
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── train.py
│       └── evaluate.py
├── tests/                  # Automated tests
├── models/                 # Serialized trained models (generated)
├── outputs/                # Metrics, predictions, and plots (generated)
├── .github/
│   └── workflows/
│       └── tests.yml
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

> The exact module names and command-line entry points should match the files included in this repository. Generated data, models, and outputs are excluded from version control by `.gitignore`.

## Environment setup

### Requirements

- Python 3.10 or newer
- Internet access for the initial dataset download
- Git (for cloning and publishing the repository)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/bike-sharing-demand-prediction.git
cd bike-sharing-demand-prediction
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the project defines optional development and notebook dependencies in `pyproject.toml`:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev,notebook]"
```

Otherwise, install the pinned or listed project dependencies with:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

Run automated tests first:

```bash
python -m pytest
```

Run the training pipeline:

```bash
python -m bike_sharing.train
```

The pipeline should download/load the hourly data, prepare features, train the candidate regressors, evaluate them on the chronological holdout set, and save the resulting artifacts.

If the package is not installed in editable mode, run commands from the repository root and ensure the package source directory is on `PYTHONPATH`, or install it using the command above.

## Methodology

### 1. Data loading and inspection

The hourly records are loaded and inspected for:

- Dataset dimensions and data types
- Missing values and duplicate rows
- Target distribution
- Date and time coverage
- Plausible ranges for weather and calendar variables

### 2. Exploratory data analysis

The analysis explores demand patterns across:

- Hour of day
- Day of week
- Month and season
- Working days and holidays
- Weather conditions
- Temperature, humidity, and wind speed

Visualizations are saved to the project output directory when the analysis pipeline is run.

### 3. Feature engineering

The model uses information available at prediction time, such as:

- Hour, weekday, month, and season
- Working-day and holiday indicators
- Weather situation
- Temperature, apparent temperature, humidity, and wind speed
- Cyclical encodings for periodic variables where implemented

For cyclical variables such as hour of day, sine/cosine transformations can represent the continuity between the end and beginning of a cycle.

### 4. Chronological train/test split

The data is ordered by timestamp before splitting. Earlier observations are used for training and later observations are held out for testing. This better reflects the forecasting setting than a random split, where future observations could be mixed into training.

For a more robust estimate, a later extension can use expanding-window or rolling-origin time-series cross-validation.

### 5. Model training

The project compares four regression models:

| Model | Role |
|---|---|
| Linear Regression | Interpretable baseline |
| Decision Tree Regressor | Non-linear, rule-based model |
| Random Forest Regressor | Ensemble of decision trees |
| Gradient Boosting Regressor | Sequential boosting ensemble |

Hyperparameters should be selected using training data only. The final test period should remain untouched until final evaluation.

### 6. Evaluation

The models are compared using:

- **MAE (Mean Absolute Error):** average absolute prediction error, in rentals.
- **RMSE (Root Mean Squared Error):** penalizes larger errors more strongly, in rentals.
- **R² (Coefficient of Determination):** proportion of target variance explained by the model relative to a mean baseline.

Lower MAE and RMSE are better. R² closer to 1 is generally better; it can be negative when a model performs worse than the mean baseline.

No performance score is claimed in this README. Actual metrics must be generated by running the pipeline on the downloaded dataset.

## Outputs

Depending on the pipeline configuration, generated artifacts include:

- Trained model files
- A model comparison table containing MAE, RMSE, and R²
- Actual-versus-predicted plots
- Residual/error analysis plots
- Exploratory data analysis figures

Generated artifacts belong in `models/` and `outputs/` and should not be committed unless intentionally publishing a small, reproducible artifact.

## Making a prediction

Use the project's prediction/evaluation interface after training. The expected input must contain the same feature columns and preprocessing assumptions used during training.

Do not manually construct a feature row with a different schema. For production use, load the saved preprocessing/model pipeline together so inference applies exactly the same transformations as training.

## Reproducibility and engineering notes

- Keep the test period separate from model selection.
- Fit preprocessing transformations on training data only.
- Do not use `cnt`, `casual`, or `registered` as predictors.
- Avoid using information that would not be known at the time a forecast is made.
- Set random seeds for stochastic estimators where applicable.
- Record dependency versions and the dataset source.
- Compare all models on the same held-out timestamps.

### Forecasting limitation

This project is a supervised regression benchmark using historical hourly observations. A chronological holdout is a useful first step, but it does not by itself guarantee robust future performance under changes in weather, city activity, infrastructure, or rider behavior. A production forecasting system should be monitored and periodically retrained using a clearly defined forecast horizon and updated data.

## Run tests

```bash
python -m pytest -v
```

## Roadmap

- [ ] Add rolling-origin time-series cross-validation.
- [ ] Tune hyperparameters without touching the final test period.
- [ ] Add prediction intervals or uncertainty estimates.
- [ ] Add model explainability with permutation importance or partial dependence.
- [ ] Package a small inference API.
- [ ] Add experiment tracking and model monitoring.

## GitHub repository metadata

**Suggested repository name**

`bike-sharing-demand-prediction`

**Description**

`Time-aware machine learning project for hourly bike rental demand prediction using weather and calendar features.`

**Topics**

`machine-learning` `regression` `time-series` `demand-forecasting` `python` `scikit-learn` `pandas` `data-science`

**Suggested initial commit**

`Initial commit: build time-aware bike sharing demand prediction pipeline`

## References

1. Fanaee-T, H. (2013). *Bike Sharing Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
2. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
3. Scikit-learn documentation: https://scikit-learn.org/stable/

## License

The dataset is distributed under the license stated on its UCI repository page (CC BY 4.0). This does not automatically determine the license of this project's source code. Add a separate `LICENSE` file if you want to specify a license for your code.
