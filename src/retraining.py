"""Automated retraining pipeline for fraud detection models."""
import os
import pickle
import shutil
from datetime import datetime
from typing import Dict, Any
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from logging_config import get_logger
from metrics_tracker import get_tracker

logger = get_logger(__name__)

MODELS_DIR = "models"
BACKUP_DIR = os.path.join(MODELS_DIR, "backups")
os.makedirs(BACKUP_DIR, exist_ok=True)


class AutoRetrainer:
    """Automatic retraining pipeline for fraud detection models."""

    def __init__(self, model_path: str = "models/tuned_best_model.pkl"):
        """Initialize retrainer."""
        self.model_path = model_path
        self.current_model = self._load_model()
        logger.info(f"AutoRetrainer initialized with model: {model_path}")

    def _load_model(self) -> HistGradientBoostingClassifier:
        """Load current model."""
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                model = pickle.load(f)
            logger.info(f"Loaded model from {self.model_path}")
            return model
        else:
            logger.warning(f"Model not found at {self.model_path}, creating new one")
            return HistGradientBoostingClassifier(random_state=42)

    def _backup_current_model(self):
        """Create backup of current model."""
        if os.path.exists(self.model_path):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = os.path.join(BACKUP_DIR, f"model_backup_{timestamp}.pkl")
            shutil.copy2(self.model_path, backup_path)
            logger.info(f"Backed up model to {backup_path}")
            return backup_path
        return None

    def prepare_retraining_data(self, labeled_data_path: str = "data/labeled_feedback.csv") -> tuple:
        """Prepare data for retraining from feedback."""
        if not os.path.exists(labeled_data_path):
            logger.warning(f"No labeled feedback found at {labeled_data_path}")
            return None, None

        try:
            df = pd.read_csv(labeled_data_path)
            
            # Validate required columns
            required_cols = ['Amount', 'Time'] + [f'V{i}' for i in range(1, 29)]
            available_cols = [col for col in required_cols if col in df.columns]
            
            if 'Class' not in df.columns and 'is_fraud' not in df.columns:
                logger.error("No target column found (Class or is_fraud)")
                return None, None

            # Get features and target
            label_col = 'Class' if 'Class' in df.columns else 'is_fraud'
            X = df[available_cols].fillna(0)
            y = df[label_col]

            logger.info(f"Prepared retraining data: {X.shape[0]} samples, {X.shape[1]} features")
            return X, y

        except Exception as e:
            logger.error(f"Failed to prepare retraining data: {e}")
            return None, None

    def train_new_model(self, X, y) -> HistGradientBoostingClassifier:
        """Train a new model on feedback data."""
        if X is None or y is None:
            logger.error("Cannot train - no data provided")
            return None

        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # Train new model
            new_model = HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
            new_model.fit(X_train, y_train)

            # Evaluate
            train_score = new_model.score(X_train, y_train)
            test_score = new_model.score(X_test, y_test)

            logger.info(f"New model trained - Train Acc: {train_score:.4f}, Test Acc: {test_score:.4f}")
            return new_model

        except Exception as e:
            logger.error(f"Failed to train new model: {e}")
            return None

    def evaluate_model_improvement(self, new_model, X_test, y_test) -> Dict[str, Any]:
        """Compare new model with current model."""
        try:
            current_score = self.current_model.score(X_test, y_test)
            new_score = new_model.score(X_test, y_test)
            improvement = new_score - current_score

            result = {
                "current_accuracy": round(current_score, 4),
                "new_accuracy": round(new_score, 4),
                "improvement": round(improvement, 4),
                "should_deploy": improvement > 0.01  # Deploy if >1% improvement
            }

            logger.info(f"Model evaluation: current={current_score:.4f}, new={new_score:.4f}, improvement={improvement:.4f}")
            return result

        except Exception as e:
            logger.error(f"Failed to evaluate model: {e}")
            return {"error": str(e), "should_deploy": False}

    def deploy_model(self, new_model) -> bool:
        """Deploy new model as production model."""
        try:
            # Backup current
            self._backup_current_model()

            # Save new model
            with open(self.model_path, 'wb') as f:
                pickle.dump(new_model, f)

            self.current_model = new_model
            logger.info(f"Successfully deployed new model to {self.model_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to deploy new model: {e}")
            return False

    def rollback_to_backup(self, backup_path: str) -> bool:
        """Rollback to previous model backup."""
        try:
            if not os.path.exists(backup_path):
                logger.error(f"Backup not found: {backup_path}")
                return False

            # Backup current problematic model
            self._backup_current_model()

            # Restore from backup
            shutil.copy2(backup_path, self.model_path)
            self.current_model = self._load_model()

            logger.warning(f"Rolled back to backup: {backup_path}")
            return True

        except Exception as e:
            logger.error(f"Rollback failed: {e}")
            return False

    def check_retraining_needed(self) -> Dict[str, Any]:
        """Check if retraining is needed based on metrics."""
        tracker = get_tracker()
        drift_info = tracker.check_drift(threshold=0.15)
        stats = tracker.get_daily_stats()

        # Conditions for retraining:
        # 1. Drift detected
        # 2. Fraud rate significantly changed
        # 3. Low prediction volume

        needs_retrain = False
        reason = []

        if drift_info.get("status") == "drift_detected":
            needs_retrain = True
            reason.append(f"Drift detected: {drift_info.get('drift_magnitude', 0):.4f}")

        total_preds = stats.get("total_predictions", 0)
        if total_preds < 10:
            reason.append("Insufficient predictions for retraining")

        result = {
            "needs_retraining": needs_retrain,
            "reason": " | ".join(reason) if reason else "No issues detected",
            "total_predictions": total_preds,
            "drift_status": drift_info.get("status")
        }

        logger.info(f"Retraining check: {result}")
        return result

    def full_retrain_pipeline(self, labeled_data_path: str = "data/labeled_feedback.csv") -> Dict[str, Any]:
        """Execute full retraining pipeline."""
        logger.info("Starting full retraining pipeline...")

        # Prepare data
        X, y = self.prepare_retraining_data(labeled_data_path)
        if X is None:
            return {"status": "failed", "reason": "Could not prepare data"}

        # Train new model
        new_model = self.train_new_model(X, y)
        if new_model is None:
            return {"status": "failed", "reason": "Could not train new model"}

        # Evaluate improvement
        X_train, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        evaluation = self.evaluate_model_improvement(new_model, X_test, y_test)

        # Deploy if improvement detected
        if evaluation.get("should_deploy"):
            deployed = self.deploy_model(new_model)
            status = "deployed" if deployed else "failed"
        else:
            status = "not_deployed"
            logger.info(f"New model not deployed - no sufficient improvement")

        return {
            "status": status,
            "evaluation": evaluation,
            "total_samples": X.shape[0],
            "total_features": X.shape[1]
        }
