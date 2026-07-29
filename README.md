# Stock Price Forecasting MLOps Project

This project builds an end-to-end stock price forecasting pipeline using Python, pandas, Prophet, XGBoost, and MLflow. It covers data ingestion, validation, feature engineering, model training, and artifact persistence.

## Project Overview

The pipeline is designed to:

- ingest raw stock market data from Excel,
- validate the incoming schema and values,
- clean and preprocess the data,
- engineer lag-based features for time-series forecasting,
- train Prophet, XGBoost, and a Prophet + XGBoost hybrid model,
- log metrics and save the best model artifact.

## Project Structure

```text
artifacts/
configs/
data/
models/
src/
  data/
  features/
  models/
  pipelines/
  logging/
```

## Requirements

The project expects Python 3.9+ and the following packages:

- pandas
- numpy
- scikit-learn
- prophet
- xgboost
- mlflow
- openpyxl
- pyyaml

You can install them with:

```bash
pip install pandas numpy scikit-learn prophet xgboost mlflow openpyxl pyyaml
```

## Configuration

The project configuration lives in [configs/config.yaml](configs/config.yaml). Key sections include:

- data paths for raw, processed, and engineered datasets,
- target and predictor columns,
- lag generation settings,
- MLflow tracking configuration,
- Prophet and XGBoost model parameters.

## Data Flow

1. Ingestion
   - Reads the Excel file from [data/raw](data/raw)
   - Standardizes column names and timestamps
   - Filters to business-day trading hours
   - Saves cleaned data to [data/processed/cleaned_stock_data.csv](data/processed/cleaned_stock_data.csv)

2. Validation
   - Checks for missing values and invalid data types
   - Writes a validation report to [data/validation_reports/latest_validation_report.txt](data/validation_reports/latest_validation_report.txt)

3. Feature Engineering
   - Selects relevant columns
   - Clips outliers
   - Generates lag features for forecasting
   - Saves engineered features to [data/processed/engineered_features.csv](data/processed/engineered_features.csv)

4. Training
   - Trains Prophet, XGBoost, and a hybrid model
   - Evaluates each model using RMSE, MAE, and R2
   - Saves the best model artifact to [models/best_model.pkl](models/best_model.pkl)

## Running the Pipeline

From the project root, run:

```bash
python -m src.pipelines.training_pipeline
```

This will execute the full workflow:

- ingestion,
- validation,
- feature engineering,
- model training,
- artifact saving.

## Notes

- The project uses a lag-based feature setup that is suitable for time-series forecasting.
- Prophet is trained with lag-based regressors derived from the target series.
- The training pipeline is designed to work even if MLflow is not configured by skipping logging when it is unavailable.

## Output Artifacts

After a successful run, you should expect:

- cleaned data in [data/processed/cleaned_stock_data.csv](data/processed/cleaned_stock_data.csv)
- engineered features in [data/processed/engineered_features.csv](data/processed/engineered_features.csv)
- validation report in [data/validation_reports/latest_validation_report.txt](data/validation_reports/latest_validation_report.txt)
- trained model artifact in [models/best_model.pkl](models/best_model.pkl)
