"""Hyperparameter tuning for fraud detection models.

This script runs RandomizedSearchCV on RandomForest and HistGradientBoosting
to find the best hyperparameters using ROC AUC as the metric, then saves the
best model to `models/tuned_best_model.pkl`.
"""
import os
import sys
import pickle

# Ensure src is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import numpy as np

from fraud_detection.feature_utils import load_data, extract_features_from_row


def tune(data_path="data/creditcard.csv", out_path="models/tuned_best_model.pkl"):
    df = load_data(data_path)
    # use a stratified sample for faster tuning
    df_sample = pd.concat([
        df[df["Class"] == 0].sample(n=min(5000, len(df[df["Class"]==0])), random_state=42),
        df[df["Class"] == 1].sample(n=min(1000, len(df[df["Class"]==1])), random_state=42)
    ])
    
    X = df_sample.apply(extract_features_from_row, axis=1).tolist()
    y = df_sample["Class"].values

    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    
    # custom scorer for ROC AUC
    def roc_scorer(est, X, y):
        return roc_auc_score(y, est.predict_proba(X)[:, 1])

    # candidate models - simpler param distributions for faster tuning
    rf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1)
    rf_params = {
        "n_estimators": [50, 100],
        "max_depth": [10, 25],
        "min_samples_split": [5, 10]
    }

    hgb = HistGradientBoostingClassifier(random_state=42)
    hgb_params = {
        "max_iter": [50, 100],
        "max_depth": [5, 10],
        "learning_rate": [0.05, 0.1]
    }

    candidates = [ ("RandomForest", rf, rf_params), ("HistGB", hgb, hgb_params) ]

    best_model = None
    best_score = -np.inf
    best_name = None

    for name, estimator, params in candidates:
        print(f"Tuning {name}...")
        rs = RandomizedSearchCV(
            estimator, params, n_iter=5, scoring=roc_scorer, cv=cv, n_jobs=1, random_state=42, verbose=0
        )
        rs.fit(X, y)
        print(f"{name} best ROC AUC: {rs.best_score_:.4f} with params: {rs.best_params_}")
        if rs.best_score_ > best_score:
            best_score = rs.best_score_
            best_model = rs.best_estimator_
            best_name = name

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(best_model, f)

    print(f"Saved best tuned model ({best_name}) with ROC AUC={best_score:.4f} to {out_path}")


if __name__ == "__main__":
    tune()
