"""Script for training a fraud detection model on a CSV dataset."""
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

from fraud_detection.feature_utils import load_data, extract_features_from_row


def train_model(data_path="data/creditcard.csv", model_path="models/upi_model.pkl"):
    df = load_data(data_path)
    # assume dataset has column 'Class' where 1=fraud, 0=normal
    X = df.apply(extract_features_from_row, axis=1).tolist()
    y = df["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)

    print(f"Model trained and saved to {model_path}")


if __name__ == "__main__":
    train_model()
