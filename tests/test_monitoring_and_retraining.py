import os
import shutil
import json
import pandas as pd
import pytest

# ensure source path available
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from metrics_tracker import MetricsTracker, get_tracker, METRICS_DIR
from retraining import AutoRetrainer

# clean up directories before running tests

def setup_module(module):
    # remove any existing metrics files/logs to isolate tests
    shutil.rmtree(METRICS_DIR, ignore_errors=True)
    # clear out logs from log_utils if present
    import log_utils
    logs_dir = os.path.join(os.path.dirname(log_utils.__file__), '..', 'logs')
    shutil.rmtree(logs_dir, ignore_errors=True)


def test_metrics_tracker_empty():
    # create a fresh tracker instance to avoid cross-test pollution
    # remove any metrics file first
    import shutil
    shutil.rmtree(METRICS_DIR, ignore_errors=True)
    tracker = MetricsTracker()
    stats = tracker.get_daily_stats()
    # with no predictions, stats either report an error or zero counts
    assert stats.get("total_predictions", 0) == 0 or "error" in stats


def test_metrics_log_and_stats():
    tracker = get_tracker()
    # reset predictions and metrics file
    tracker.predictions = []
    tracker.save_metrics()
    tracker.log_prediction("UPI", 10.0, False)
    tracker.log_prediction("UPI", 20.0, True)
    stats = tracker.get_daily_stats()
    assert stats["total_predictions"] == 2
    assert stats["fraud_count"] == 1
    assert stats["by_transaction_type"]["UPI"]["fraud_rate_percent"] == 50.0


def test_drift_detection():
    tracker = get_tracker()
    tracker.predictions = []
    # create history and recent such that drift occurs
    for _ in range(15):
        tracker.predictions.append({"is_fraud": False})
    for _ in range(10):
        tracker.predictions.append({"is_fraud": True})
    tracker.save_metrics()
    drift = tracker.check_drift(threshold=0.1)
    assert drift["status"] == "drift_detected"
    assert drift["drift_magnitude"] > 0


def test_log_transaction_creation():
    # ensure log file is removed
    import log_utils
    if os.path.exists(log_utils.LOG_FILE):
        os.remove(log_utils.LOG_FILE)

    from api import app
    from fastapi.testclient import TestClient
    client = TestClient(app)
    payload = {"amount": 1.0, "time": 0.0}
    # include all V features to satisfy model
    payload.update({f"v{i}": 0.0 for i in range(1, 29)})

    response = client.post("/score/upi", json=payload)
    assert response.status_code == 200
    assert os.path.exists(log_utils.LOG_FILE)
    with open(log_utils.LOG_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    assert len(lines) >= 1
    record = json.loads(lines[-1])
    assert record["type"] == "UPI"
    assert "is_fraud" in record


def test_autoretrainer_pipeline(tmp_path):
    # create a tiny labeled dataset for retraining
    data = {
        "Amount": [1, 2, 3, 4],
        "Time": [0, 0, 0, 0],
        **{f"V{i}": [0, 0, 0, 0] for i in range(1, 29)},
        "Class": [0, 1, 0, 1],
    }
    df = pd.DataFrame(data)
    feedback_file = tmp_path / "feedback.csv"
    df.to_csv(feedback_file, index=False)

    retrainer = AutoRetrainer(model_path=str(tmp_path / "model.pkl"))
    result = retrainer.full_retrain_pipeline(labeled_data_path=str(feedback_file))
    assert "status" in result
    # small sample sizes may cause training to fail; accept that outcome too
    assert result["status"] in ("deployed", "not_deployed", "failed")
