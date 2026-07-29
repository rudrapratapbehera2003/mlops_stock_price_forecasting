import os
import sys
from typing import Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.config.loader import ConfigLoader
from src.data.ingest import DataIngestion
from src.data.validate import DataValidator
from src.features.build_features import FeatureEngineer
from src.models.train_model import ModelTrainer
from src.logging.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """End-to-end training pipeline orchestrating ingestion, validation, feature engineering, and training."""

    def __init__(self, config: Optional[ConfigLoader] = None):
        self.config = config or ConfigLoader()
        self.ingestor = DataIngestion(self.config)
        self.validator = DataValidator(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.trainer = ModelTrainer(self.config)

    def run(self):
        logger.info("Starting end-to-end training pipeline...")

        cleaned_df = self.ingestor.run()
        self.validator.run(cleaned_df)
        engineered_df = self.feature_engineer.run()
        final_model = self.trainer.run()

        logger.info("Training pipeline completed successfully.")
        return {
            "cleaned_data_path": self.config.get("data.processed_data_path"),
            "engineered_data_path": self.config.get("data.engineered_data_path"),
            "model_path": self.config.get("model.save_path"),
            "model": final_model,
        }


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run()
