"""Module for IMPS (Immediate Payment Service) fraud detection."""
import pickle
from .feature_utils import extract_features

# Use tuned best model for IMPS as well
MODEL_PATHS = [
    "models/tuned_best_model.pkl",
    "models/best_model.pkl",
    "models/imps_model.pkl"
]

_model = None
for path in MODEL_PATHS:
    try:
        with open(path, "rb") as f:
            _model = pickle.load(f)
        break
    except FileNotFoundError:
        continue


def detect_fraud(transaction):
    """Run the trained model to score an IMPS transaction.

    Returns True if the score exceeds threshold (0.7 by default).
    """
    if _model is None:
        raise RuntimeError("Model not found, train one using the CLI first.")
    features = extract_features(transaction)
    expected = getattr(_model, "n_features_in_", None)
    if expected is not None and len(features) != expected:
        if len(features) > expected:
            features = features[:expected]
        else:
            features = features + [0.0] * (expected - len(features))
    score = _model.predict_proba([features])[0, 1]
    return bool(score > 0.7)
