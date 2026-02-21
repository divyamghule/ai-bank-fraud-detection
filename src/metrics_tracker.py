"""Monitoring and metrics tracking for fraud detection models."""
import json
import os
from datetime import datetime
from typing import Dict, List, Any
import numpy as np

from logging_config import get_logger

logger = get_logger(__name__)

METRICS_DIR = "metrics"
os.makedirs(METRICS_DIR, exist_ok=True)


class MetricsTracker:
    """Track predictions and model performance metrics."""

    def __init__(self, metrics_file: str = None):
        """Initialize metrics tracker."""
        self.metrics_file = metrics_file or os.path.join(
            METRICS_DIR, f"metrics_{datetime.now().strftime('%Y%m%d')}.json"
        )
        self.predictions: List[Dict[str, Any]] = []
        self.load_existing_metrics()
        logger.info(f"MetricsTracker initialized: {self.metrics_file}")

    def load_existing_metrics(self):
        """Load existing metrics from file if it exists."""
        if os.path.exists(self.metrics_file):
            try:
                with open(self.metrics_file, 'r') as f:
                    self.predictions = json.load(f)
                logger.info(f"Loaded {len(self.predictions)} existing predictions")
            except Exception as e:
                logger.warning(f"Could not load metrics: {e}")
                self.predictions = []

    def log_prediction(self, txn_type: str, amount: float, is_fraud: bool, score: float = None):
        """Log a single prediction."""
        record = {
            "timestamp": datetime.now().isoformat(),
            "transaction_type": txn_type,
            "amount": amount,
            "is_fraud": is_fraud,
            "score": score or 0.0
        }
        self.predictions.append(record)
        self.save_metrics()
        logger.debug(f"Logged prediction: {txn_type}, is_fraud={is_fraud}")

    def save_metrics(self):
        """Save metrics to file."""
        try:
            with open(self.metrics_file, 'w') as f:
                json.dump(self.predictions, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save metrics: {e}")

    def get_daily_stats(self) -> Dict[str, Any]:
        """Get daily statistics about predictions."""
        if not self.predictions:
            return {"error": "No predictions yet"}

        total = len(self.predictions)
        fraud_count = sum(1 for p in self.predictions if p.get("is_fraud"))
        fraud_rate = (fraud_count / total * 100) if total > 0 else 0

        stats = {
            "total_predictions": total,
            "fraud_count": fraud_count,
            "fraud_rate_percent": round(fraud_rate, 2),
            "by_transaction_type": {}
        }

        # Group by transaction type
        for txn_type in ["UPI", "DEBIT_CARD", "CREDIT_CARD", "IMPS"]:
            type_preds = [p for p in self.predictions if p.get("transaction_type") == txn_type]
            if type_preds:
                type_fraud = sum(1 for p in type_preds if p.get("is_fraud"))
                stats["by_transaction_type"][txn_type] = {
                    "total": len(type_preds),
                    "fraud_count": type_fraud,
                    "fraud_rate_percent": round(type_fraud / len(type_preds) * 100, 2)
                }

        return stats

    def get_recent_predictions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the most recent predictions."""
        return self.predictions[-limit:] if self.predictions else []

    def check_drift(self, threshold: float = 0.1) -> Dict[str, Any]:
        """Check for model drift by comparing recent vs historical fraud rates."""
        if len(self.predictions) < 20:
            return {"status": "insufficient_data", "message": "Not enough predictions for drift detection"}

        # Recent: last 10 predictions
        recent_preds = self.predictions[-10:]
        recent_fraud_rate = sum(1 for p in recent_preds if p.get("is_fraud")) / len(recent_preds)

        # Historical: all before recent
        hist_preds = self.predictions[:-10]
        hist_fraud_rate = sum(1 for p in hist_preds if p.get("is_fraud")) / len(hist_preds)

        drift = abs(recent_fraud_rate - hist_fraud_rate)
        is_drift = drift > threshold

        result = {
            "status": "drift_detected" if is_drift else "normal",
            "recent_fraud_rate": round(recent_fraud_rate, 4),
            "historical_fraud_rate": round(hist_fraud_rate, 4),
            "drift_magnitude": round(drift, 4),
            "threshold": threshold
        }

        if is_drift:
            logger.warning(f"Model drift detected: {drift:.4f} > {threshold}")
        else:
            logger.info(f"No drift detected: {drift:.4f} <= {threshold}")

        return result


# Global tracker instance
_tracker = None


def get_tracker() -> MetricsTracker:
    """Get or create the global metrics tracker."""
    global _tracker
    if _tracker is None:
        _tracker = MetricsTracker()
    return _tracker
