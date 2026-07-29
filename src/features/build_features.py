import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
from src.config.loader import ConfigLoader
from src.logging.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:

    def __init__(self, config: ConfigLoader):
        self.config = config
        self.processed_path = self.config.get("data.processed_data_path")
        self.target_col = self.config.get("data.target_column", "stock_price")
        self.predictor_col = self.config.get("data.predictor_column", "nasdaq_index")
        self.lag_steps = self.config.get("data.lag_steps", [1, 2, 3, 4])
        self.feature_output_path = self.config.get(
            "data.engineered_data_path", "data/processed/engineered_features.csv"
        )

    def load_cleaned_data(self) -> pd.DataFrame:
        
        if not os.path.exists(self.processed_path):
            logger.error(f"Cleaned baseline data missing at: {self.processed_path}")
            raise FileNotFoundError(f"Cleaned data file not found at: {self.processed_path}")

        df = pd.read_csv(self.processed_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.sort_values(by="timestamp").reset_index(drop=True)

    def select_relevant_columns(self, df: pd.DataFrame) -> pd.DataFrame:

        required_cols = ["timestamp", self.target_col, self.predictor_col]
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            logger.error(f"Missing required columns in dataset: {missing_cols}")
            raise KeyError(f"Missing required columns: {missing_cols}")

        logger.info(f"Retaining core columns: {required_cols}")
        return df[required_cols].copy()

    def clip_outliers_iqr(self, df: pd.DataFrame, column_name: str) -> pd.DataFrame:

        df_clipped = df.copy()

        Q1 = df_clipped[column_name].quantile(0.25)
        Q3 = df_clipped[column_name].quantile(0.75)
        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers_count = (
            (df_clipped[column_name] > upper_limit) | (df_clipped[column_name] < lower_limit)
        ).sum()

        logger.info(
            f"Found {outliers_count} outliers in '{column_name}'. "
            f"Clipping to range [{lower_limit:.2f}, {upper_limit:.2f}]"
        )

        df_clipped[column_name] = df_clipped[column_name].clip(
            lower=lower_limit, upper=upper_limit
        )

        return df_clipped

    def generate_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:

        logger.info(
            f"Generating target-based lags for '{self.target_col}' across steps: {self.lag_steps}"
        )
        feature_df = df.copy()

        for lag in self.lag_steps:
            feature_df[f"lag_{lag}"] = feature_df[self.target_col].shift(lag)

        initial_len = len(feature_df)
        feature_df = feature_df.dropna().reset_index(drop=True)
        logger.info(f"Clipped {initial_len - len(feature_df)} rows containing empty lag slots.")

        return feature_df

    def run_feature_pipeline(self) -> pd.DataFrame:

        logger.info("Starting production feature engineering pipeline...")
        df = self.load_cleaned_data()

        df_filtered = self.select_relevant_columns(df)

        df_clean = self.clip_outliers_iqr(df_filtered, column_name=self.target_col)

        engineered_df = self.generate_lag_features(df_clean)

        os.makedirs(os.path.dirname(self.feature_output_path), exist_ok=True)
        engineered_df.to_csv(self.feature_output_path, index=False)
        
        logger.info(
            f"Feature engineering successful. Matrix saved to: {self.feature_output_path}"
        )
        logger.info(f"Final feature set columns: {list(engineered_df.columns)}")
        return engineered_df

    def run(self) -> pd.DataFrame:
        """Public entrypoint used by the training pipeline orchestrator."""
        return self.run_feature_pipeline()


if __name__ == "__main__":
    config_loader = ConfigLoader()
    engineer = FeatureEngineer(config=config_loader)
    engineer.run_feature_pipeline()