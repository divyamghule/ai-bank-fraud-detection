"""Tests for FastAPI endpoint."""
import pytest
import sys
import os

# Add to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from api import app, Transaction, transaction_to_dict
from fastapi.testclient import TestClient

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "endpoints" in data


def test_score_upi():
    """Test UPI scoring endpoint."""
    payload = {
        "amount": 50.0,
        "time": 0.0,
        "v1": 0.0, "v2": 0.0, "v3": 0.0, "v4": 0.0, "v5": 0.0,
        "v6": 0.0, "v7": 0.0, "v8": 0.0, "v9": 0.0, "v10": 0.0,
        "v11": 0.0, "v12": 0.0, "v13": 0.0, "v14": 0.0, "v15": 0.0,
        "v16": 0.0, "v17": 0.0, "v18": 0.0, "v19": 0.0, "v20": 0.0,
        "v21": 0.0, "v22": 0.0, "v23": 0.0, "v24": 0.0, "v25": 0.0,
        "v26": 0.0, "v27": 0.0, "v28": 0.0,
        "location": "Mumbai",
        "ip_address": "203.0.113.5",
        "channel": "mobile",
        "transaction_type": "upi"
    }
    response = client.post("/score/upi", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_type"] == "UPI"
    assert "is_fraud" in data
    assert isinstance(data["is_fraud"], bool)


def test_score_debit():
    """Test Debit Card scoring endpoint."""
    payload = {
        "amount": 75.0,
        "time": 0.0,
        "v1": 0.0, "v2": 0.0, "v3": 0.0, "v4": 0.0, "v5": 0.0,
        "v6": 0.0, "v7": 0.0, "v8": 0.0, "v9": 0.0, "v10": 0.0,
        "v11": 0.0, "v12": 0.0, "v13": 0.0, "v14": 0.0, "v15": 0.0,
        "v16": 0.0, "v17": 0.0, "v18": 0.0, "v19": 0.0, "v20": 0.0,
        "v21": 0.0, "v22": 0.0, "v23": 0.0, "v24": 0.0, "v25": 0.0,
        "v26": 0.0, "v27": 0.0, "v28": 0.0
    }
    response = client.post("/score/debit", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_type"] == "DEBIT_CARD"
    assert isinstance(data["is_fraud"], bool)


def test_score_creditcard():
    """Test Credit Card scoring endpoint."""
    payload = {
        "amount": 100.0,
        "time": 0.0,
        "v1": 0.0, "v2": 0.0, "v3": 0.0, "v4": 0.0, "v5": 0.0,
        "v6": 0.0, "v7": 0.0, "v8": 0.0, "v9": 0.0, "v10": 0.0,
        "v11": 0.0, "v12": 0.0, "v13": 0.0, "v14": 0.0, "v15": 0.0,
        "v16": 0.0, "v17": 0.0, "v18": 0.0, "v19": 0.0, "v20": 0.0,
        "v21": 0.0, "v22": 0.0, "v23": 0.0, "v24": 0.0, "v25": 0.0,
        "v26": 0.0, "v27": 0.0, "v28": 0.0
    }
    response = client.post("/score/creditcard", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_type"] == "CREDIT_CARD"
    assert isinstance(data["is_fraud"], bool)


def test_score_imps():
    """Test IMPS scoring endpoint."""
    payload = {
        "amount": 150.0,
        "time": 0.0,
        "v1": 0.0, "v2": 0.0, "v3": 0.0, "v4": 0.0, "v5": 0.0,
        "v6": 0.0, "v7": 0.0, "v8": 0.0, "v9": 0.0, "v10": 0.0,
        "v11": 0.0, "v12": 0.0, "v13": 0.0, "v14": 0.0, "v15": 0.0,
        "v16": 0.0, "v17": 0.0, "v18": 0.0, "v19": 0.0, "v20": 0.0,
        "v21": 0.0, "v22": 0.0, "v23": 0.0, "v24": 0.0, "v25": 0.0,
        "v26": 0.0, "v27": 0.0, "v28": 0.0
    }
    response = client.post("/score/imps", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_type"] == "IMPS"
    assert isinstance(data["is_fraud"], bool)


def test_transaction_to_dict():
    """Test transaction conversion helper."""
    txn = Transaction(amount=50.0, time=0.0, v1=1.5, location="Mumbai", ip_address="203.0.113.5", channel="mobile", transaction_type="upi")
    txn_dict = transaction_to_dict(txn)
    assert txn_dict["Amount"] == 50.0
    assert txn_dict["V1"] == 1.5
    assert all(f"V{i}" in txn_dict for i in range(1, 29))


def test_metrics_endpoints():
    # ensure at least one prediction to populate metrics
    payload = {"amount": 10.0, "time": 0.0}
    payload.update({f"v{i}": 0.0 for i in range(1, 29)})
    client.post("/score/upi", json=payload)

    # check /metrics
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("status") == "success"
    assert "metrics" in data

    # check /metrics/recent
    resp2 = client.get("/metrics/recent", params={"limit": 5})
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2.get("status") == "success"
    assert isinstance(data2.get("recent_predictions"), list)

    # check drift endpoint -- may return normal or drift
    resp3 = client.get("/drift/check")
    assert resp3.status_code == 200
    d3 = resp3.json()
    assert d3.get("status") == "success"
    assert "drift_detection" in d3
