"""Tests for credit card and IMPS fraud detection."""
import pytest
from fraud_detection import detect_creditcard_fraud, detect_imps_fraud


def test_creditcard_fraud():
    """Test credit card transaction fraud detection."""
    txn = {f"V{i}": 0.0 for i in range(1, 29)}
    txn.update({"Amount": 50, "Time": 0})
    assert detect_creditcard_fraud(txn) is False


def test_imps_fraud():
    """Test IMPS transaction fraud detection."""
    txn = {f"V{i}": 0.0 for i in range(1, 29)}
    txn.update({"Amount": 100, "Time": 0})
    assert detect_imps_fraud(txn) is False
