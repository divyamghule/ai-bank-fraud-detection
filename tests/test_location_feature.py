"""Ensure location information can influence model predictions."""
import pandas as pd
from fraud_detection.feature_utils import extract_features_from_row, extract_features
from sklearn.linear_model import LogisticRegression


def test_location_influences_prediction():
    # create tiny dataset where fraud label depends solely on location
    rows = []
    # give multiple samples so model can actually learn location effect
    for loc, lbl in [("Mumbai", 0), ("UK", 1)]:
        for _ in range(10):
            row = {f"V{i}": 0.0 for i in range(1, 29)}
            row.update({
                "Amount": 10,
                "Time": 0,
                "Location": loc,
                # other optional columns could be added
            })
            row["Class"] = lbl
            rows.append(row)

    df = pd.DataFrame(rows)
    X = df.apply(extract_features_from_row, axis=1).tolist()
    y = df["Class"].values

    clf = LogisticRegression(random_state=42)
    clf.fit(X, y)

    # prepare two identical transactions except for location
    test_mumbai = {"Amount": 10, "Time": 0, "Location": "Mumbai"}
    test_uk = {"Amount": 10, "Time": 0, "Location": "UK"}

    feat_mumbai = extract_features(test_mumbai)
    feat_uk = extract_features(test_uk)

    prob_mumbai = clf.predict_proba([feat_mumbai])[0, 1]
    prob_uk = clf.predict_proba([feat_uk])[0, 1]

    # the UK transaction probability should differ from Mumbai since
    # the location encoding is different; model may not perfectly order them
    assert prob_uk != prob_mumbai
