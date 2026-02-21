"""Utility for logging transaction scores and detecting drift."""
import json
import os
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs')
LOG_FILE = os.path.join(LOG_DIR, 'transactions.log')


def ensure_log_dir():
    os.makedirs(LOG_DIR, exist_ok=True)


def log_transaction(txn_type: str, features: dict, is_fraud: bool):
    """Append a json line with transaction metadata and prediction."""
    ensure_log_dir()
    record = {
        'timestamp': datetime.utcnow().isoformat(),
        'type': txn_type,
        'features': features,
        'is_fraud': bool(is_fraud)
    }
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')


def read_logs():
    """Yield records from the log file."""
    if not os.path.exists(LOG_FILE):
        return
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
