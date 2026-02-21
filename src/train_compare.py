"""Train and compare multiple models, save the best one."""
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import pickle
import os

from fraud_detection.feature_utils import load_data, extract_features_from_row


def train_and_compare(data_path="data/creditcard.csv", model_out="models/best_model.pkl"):
    df = load_data(data_path)
    X = df.apply(extract_features_from_row, axis=1).tolist()
    y = df["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
        "HistGB": HistGradientBoostingClassifier(random_state=42)
    }

    results = {}

    for name, clf in models.items():
        print(f"Training {name}...")
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, probs)
        ap = average_precision_score(y_test, probs)
        results[name] = {"model": clf, "roc_auc": roc, "avg_precision": ap}
        print(f"{name} - ROC AUC: {roc:.4f}, Avg Precision: {ap:.4f}")

    # choose best by roc_auc
    best_name = max(results.keys(), key=lambda n: results[n]["roc_auc"])
    best_model = results[best_name]["model"]

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(best_model, f)

    print(f"Best model: {best_name} saved to {model_out}")


if __name__ == "__main__":
    train_and_compare()
