import os
import pytest
import pickle

from fraud_detection.upimodule import detect_fraud


def test_model_file_exists():
    assert os.path.exists("models/upi_model.pkl"), "Model must be trained first"


def test_detect_fraud_raises_without_model(tmp_path, monkeypatch):
    # simulate no model
    monkeypatch.setattr('fraud_detection.upimodule._model', None)
    with pytest.raises(RuntimeError):
        detect_fraud({'Amount': 10})
