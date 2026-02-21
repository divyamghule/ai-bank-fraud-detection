import pytest
from fraud_detection import detect_upi_fraud, detect_debitcard_fraud


def test_upi_fraud():
    txn = {'id': 1, 'amount': 50, 'type': 'UPI'}
    assert detect_upi_fraud(txn) is False


def test_debitcard_fraud():
    txn = {'id': 2, 'amount': 200, 'type': 'DebitCard'}
    assert detect_debitcard_fraud(txn) is False
