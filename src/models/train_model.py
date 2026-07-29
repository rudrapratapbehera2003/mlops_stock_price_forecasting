import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from contextlib import nullcontext
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import mlflow
    import mlflow.prophet
    import mlflow.xgboost
except ImportError:  # pragma: no cover - optional dependency in minimal environments
    mlflow = None

from src.config.loader import ConfigLoader
from src.data.data_transformation import TimeSeriesDataTransformer
from src.logging.logger import get_logger

logger = get_logger(__name__)


class ProphetXGBHybrid:
    def __init__(
        self,
        prophet_params: dict,
        xgb_params: dict,
        target_col: str = "stock_price",
        predictor_col: str = "nasdaq_index",
    ):
        self.prophet_params = prophet_params
        self.xgb_params = xgb_params
        self.target_col = target_col
        self.predictor_col = predictor_col
        self.prophet_model = None
        self.xgb_model = None

    def fit(self, df: pd.DataFrame, feature_cols: list, feature_frame: Optional[pd.DataFrame] = None):
        df_prophet = df.rename(columns={"timestamp": "ds", self.target_col: "y"})
        self.prophet_model = Prophet(**self.prophet_params)

        self.feature_cols = [c for c in feature_cols if c != self.target_col]
        reg_cols = [c for c in self.feature_cols if c in df_prophet.columns]
        for reg in reg_cols:
            self.prophet_model.add_regressor(reg)

        fit_df = pd.DataFrame({"ds": df_prophet["ds"], "y": df_prophet["y"]})
        for reg in reg_cols:
            if feature_frame is not None and reg in feature_frame.columns:
                fit_df[reg] = feature_frame[reg].values
            elif reg in df.columns:
                fit_df[reg] = df[reg].values
        self.prophet_model.fit(fit_df)

        pred_df_full = fit_df[["ds"] + reg_cols] if reg_cols else fit_df[["ds"]]
        prophet_preds = self.prophet_model.predict(pred_df_full)["yhat"].values
        residuals = df[self.target_col].values - prophet_preds

        xgb_input = feature_frame[feature_cols] if feature_frame is not None else df[feature_cols]
        self.xgb_model = xgb.XGBRegressor(**self.xgb_params)
        self.xgb_model.fit(xgb_input, residuals)
        return self

    def predict(self, df: pd.DataFrame, feature_cols: list, feature_frame: Optional[pd.DataFrame] = None) -> np.ndarray:
        df_prophet = df.rename(columns={"timestamp": "ds", self.target_col: "y"})

        reg_cols = [c for c in getattr(self, "feature_cols", []) if c in df_prophet.columns]
        pred_df = pd.DataFrame({"ds": df_prophet["ds"]})
        for reg in reg_cols:
            if feature_frame is not None and reg in feature_frame.columns:
                pred_df[reg] = feature_frame[reg].values
            elif reg in df.columns:
                pred_df[reg] = df[reg].values
        prophet_preds = self.prophet_model.predict(pred_df)["yhat"].values

        xgb_input = feature_frame[feature_cols] if feature_frame is not None else df[feature_cols]
        xgb_residual_preds = self.xgb_model.predict(xgb_input)

        return prophet_preds + xgb_residual_preds


class ModelTrainer:
    def __init__(self, config: ConfigLoader):
        self.config = config
        self.best_model_path = self.config.get("model.save_path", "models/best_model.pkl")
        self.experiment_name = self.config.get("mlflow.experiment_name", "stock_price_forecasting")
        self.target_col = self.config.get("data.target_column", "stock_price")
        self.predictor_col = self.config.get("data.predictor_column", "nasdaq_index")

        self.xgb_params = self.config.get(
            "model.xgb",
            {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "random_state": 42},
        )
        self.prophet_params = self.config.get(
            "model.prophet",
            {"daily_seasonality": True, "weekly_seasonality": True, "yearly_seasonality": True},
        )

    def evaluate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        rmse = float(np.sqrt(mean_squared_error(y_pred, y_true)))
        mae = float(mean_absolute_error(y_pred, y_true))
        r2 = float(r2_score(y_pred, y_true))
        return {"RMSE": rmse, "MAE": mae, "R2": r2}

    def evaluate_xgboost(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series
    ) -> dict:
        logger.info("Evaluating Pure XGBoost")
        model = xgb.XGBRegressor(**self.xgb_params)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        metrics = self.evaluate_metrics(y_test.values, predictions)

        with nullcontext() if mlflow is None else mlflow.start_run(run_name="XGBoost_Evaluation") as _:
            if mlflow is not None:
                mlflow.log_params(self.xgb_params)
                mlflow.log_metrics(metrics)

        logger.info(f"XGBoost Test Metrics: {metrics}")
        return metrics

    def evaluate_prophet(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
        logger.info("Evaluating Pure Prophet")
        df_train = train_df.rename(columns={"timestamp": "ds", self.target_col: "y"})
        df_test = test_df.rename(columns={"timestamp": "ds", self.target_col: "y"})

        model = Prophet(**self.prophet_params)
        # select numeric columns only (like your example)
        numerical_cols_ph = df_train.select_dtypes(include=["number"]).columns.tolist()
        reg_cols = [c for c in numerical_cols_ph if c not in ["y"]]
        for reg in reg_cols:
            model.add_regressor(reg)

        fit_df = df_train[["ds", "y"] + reg_cols] if reg_cols else df_train[["ds", "y"]]
        model.fit(fit_df)

        pred_df = df_test[["ds"] + reg_cols] if reg_cols else df_test[["ds"]]
        forecast = model.predict(pred_df)
        aligned_test = df_test.set_index("ds").loc[forecast["ds"]].reset_index()
        predictions = forecast["yhat"].values
        metrics = self.evaluate_metrics(aligned_test["y"].values, predictions)

        with nullcontext() if mlflow is None else mlflow.start_run(run_name="Prophet_Evaluation") as _:
            if mlflow is not None:
                mlflow.log_params(self.prophet_params)
                mlflow.log_metrics(metrics)

        logger.info(f"Prophet Test Metrics: {metrics}")
        return metrics

    def evaluate_hybrid(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_cols: list,
        train_features: Optional[pd.DataFrame] = None,
        test_features: Optional[pd.DataFrame] = None,
    ) -> tuple[dict, ProphetXGBHybrid]:
        logger.info("Evaluating Prophet + XGBoost Hybrid")

        hybrid_model = ProphetXGBHybrid(
            prophet_params=self.prophet_params,
            xgb_params=self.xgb_params,
            target_col=self.target_col,
            predictor_col=self.predictor_col,
        )

        hybrid_model.fit(train_df, feature_cols, feature_frame=train_features)
        predictions = hybrid_model.predict(test_df, feature_cols, feature_frame=test_features)

        metrics = self.evaluate_metrics(test_df[self.target_col].values, predictions)

        with nullcontext() if mlflow is None else mlflow.start_run(run_name="Prophet_XGBoost_Hybrid_Evaluation") as _:
            if mlflow is not None:
                mlflow.log_params({f"xgb_{k}": v for k, v in self.xgb_params.items()})
                mlflow.log_params({f"prophet_{k}": v for k, v in self.prophet_params.items()})
                mlflow.log_metrics(metrics)

        logger.info(f"Hybrid Model Test Metrics: {metrics}")
        return metrics, hybrid_model

    def retrain_champion_on_full_data(
        self, champion_type: str, full_df: pd.DataFrame, feature_cols: list
    ):
        logger.info(f"Retraining Champion ({champion_type}) on 100% Full Dataset")

        if champion_type == "XGBoost":
            X_full = full_df[feature_cols]
            y_full = full_df[self.target_col]
            final_model = xgb.XGBRegressor(**self.xgb_params)
            final_model.fit(X_full, y_full)

            with nullcontext() if mlflow is None else mlflow.start_run(run_name="XGBoost_Champion_FullData") as _:
                if mlflow is not None:
                    mlflow.log_params(self.xgb_params)
                    mlflow.xgboost.log_model(final_model, artifact_path="final_model")

        elif champion_type == "Prophet":
            df_full = full_df.rename(columns={"timestamp": "ds", self.target_col: "y"})
            # Use numeric feature columns as regressors (exclude timestamp and target)
            final_model = Prophet(**self.prophet_params)
            numerical_cols_full = df_full.select_dtypes(include=["number"]).columns.tolist()
            reg_cols = [c for c in numerical_cols_full if c not in ["y"]]
            for reg in reg_cols:
                final_model.add_regressor(reg)

            fit_df = df_full[["ds", "y"] + reg_cols] if reg_cols else df_full[["ds", "y"]]
            final_model.fit(fit_df)

            with nullcontext() if mlflow is None else mlflow.start_run(run_name="Prophet_Champion_FullData") as _:
                if mlflow is not None:
                    mlflow.log_params(self.prophet_params)
                    mlflow.prophet.log_model(final_model, artifact_path="final_model")

        else:
            final_model = ProphetXGBHybrid(
                prophet_params=self.prophet_params,
                xgb_params=self.xgb_params,
                target_col=self.target_col,
                predictor_col=self.predictor_col,
            )
            final_model.fit(full_df, feature_cols)

            with nullcontext() if mlflow is None else mlflow.start_run(run_name="Hybrid_Champion_FullData") as _:
                if mlflow is not None:
                    mlflow.log_params({f"xgb_{k}": v for k, v in self.xgb_params.items()})
                    mlflow.log_params({f"prophet_{k}": v for k, v in self.prophet_params.items()})

        os.makedirs(os.path.dirname(self.best_model_path), exist_ok=True)
        joblib.dump(final_model, self.best_model_path)
        logger.info(f"Final full-dataset champion ({champion_type}) saved to: {self.best_model_path}")

        return final_model

    def run_training_pipeline(self):
        tracking_uri = self.config.get("mlflow.tracking_uri")
        if tracking_uri and mlflow is not None:
            mlflow.set_tracking_uri(tracking_uri)

        transformer = TimeSeriesDataTransformer(self.config)
        df = transformer.load_engineered_data()
        X_scaled = transformer.prepare_scaled_features(df)

        test_size = self.config.get("data.test_size_split", 0.2)
        split_idx = int(len(df) * (1 - test_size))

        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        feature_cols = X_scaled.columns.tolist()
        train_features = pd.DataFrame(
            X_scaled.iloc[:split_idx].values, columns=feature_cols, index=train_df.index
        )
        test_features = pd.DataFrame(
            X_scaled.iloc[split_idx:].values, columns=feature_cols, index=test_df.index
        )

        X_train, y_train = train_features, train_df[self.target_col]
        X_test, y_test = test_features, test_df[self.target_col]

        if mlflow is not None:
            mlflow.set_experiment(self.experiment_name)

        xgb_metrics = self.evaluate_xgboost(X_train, X_test, y_train, y_test)
        prophet_metrics = self.evaluate_prophet(train_df, test_df)
        hybrid_metrics, _ = self.evaluate_hybrid(
            train_df,
            test_df,
            feature_cols,
            train_features=train_features,
            test_features=test_features,
        )

        metrics_summary = {
            "XGBoost": xgb_metrics["RMSE"],
            "Prophet": prophet_metrics["RMSE"],
            "Prophet_XGBoost_Hybrid": hybrid_metrics["RMSE"],
        }

        champion_type = min(metrics_summary, key=metrics_summary.get)
        logger.info(f"Tournament Results (RMSE): {metrics_summary}")
        logger.info(f"CHAMPION: {champion_type} with RMSE: {metrics_summary[champion_type]:.4f}")

        final_model = self.retrain_champion_on_full_data(
            champion_type, df, feature_cols
        )
        return final_model

    def run(self):
        """Public entrypoint used by the training pipeline orchestrator."""
        return self.run_training_pipeline()


if __name__ == "__main__":
    config_loader = ConfigLoader()
    trainer = ModelTrainer(config=config_loader)
    trainer.run_training_pipeline()