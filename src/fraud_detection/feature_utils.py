"""Utilities for loading data and extracting features."""
import pandas as pd
"""Utilities for loading data and extracting features.

This module contains simple feature-engineering helpers used by the
training and scoring scripts. It uses the Kaggle `creditcard.csv` layout as
an example (columns V1..V28, Time, Amount, Class).
"""
import math
import numpy as np
import pandas as pd


def load_data(path="data/creditcard.csv"):
    """Load a CSV dataset into a DataFrame."""
    return pd.read_csv(path)


def _time_hour(sec):
    """Convert seconds-since-start into an hour of day (0-23).

    The original dataset's `Time` is seconds from the first transaction; we
    map that into a cyclic hour feature which can be useful for time-based
    anomalies.
    """
    try:
        h = int((sec % 86400) // 3600)
        return h
    except Exception:
        return 0


def _encode_string(val):
    """Simple deterministic encoding for a string value.

    Converts the input to a numeric feature by summing character codes and
    taking a modulus. This avoids the randomness of Python's hash and
    reduces collisions for short categorical strings like locations.
    """
    if pd.isna(val) or val is None:
        return 0.0
    try:
        s = str(val)
        total = sum(ord(c) for c in s)
        return float(total % 1000)
    except Exception:
        return 0.0


def extract_features_from_row(row):
    """Take a pandas Series (row) and return a list of numeric features.

    Features returned (in order): V1..V28, log1p(Amount), hour_of_day, plus
    optional encodings of categorical columns such as Location, IP Address,
    TransactionType, Channel, etc. If those columns aren't present they are
    simply skipped.
    """
    features = []
    for i in range(1, 29):
        features.append(row.get(f"V{i}", 0.0))

    # transformed amount
    amt = row.get("Amount", 0.0)
    try:
        amt_log = math.log1p(float(amt))
    except Exception:
        amt_log = 0.0
    features.append(amt_log)

    # hour-of-day feature derived from Time
    hour = _time_hour(row.get("Time", 0))
    features.append(float(hour))

    # encode additional categorical information if provided
    for col in ["Location", "IP Address", "TransactionType", "Channel"]:
        if col in row.index:
            features.append(_encode_string(row.get(col)))

    return features


def extract_features(transaction):
    """Convert a transaction dict into the feature list.

    The `transaction` dict is expected to contain keys like `V1`..`V28`,
    `Amount`, and `Time`. Additional categorical keys such as `Location`,
    `IP Address`, `TransactionType`, `Channel` will also be encoded if
    present.
    """
    features = []
    for i in range(1, 29):
        features.append(float(transaction.get(f"V{i}", 0.0)))

    amt = transaction.get("Amount", 0.0)
    try:
        amt_log = math.log1p(float(amt))
    except Exception:
        amt_log = 0.0
    features.append(amt_log)

    hour = _time_hour(transaction.get("Time", 0))
    features.append(float(hour))

    for key in ["Location", "IP Address", "TransactionType", "Channel"]:
        if key in transaction:
            features.append(_encode_string(transaction.get(key)))

    return features
