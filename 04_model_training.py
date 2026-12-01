"""Step 4 — Train and compare models, then pick a decision threshold.

Run:  python 04_model_training.py
"""
from __future__ import annotations

from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

features_module = import_module("03_feature_engineering")
load_data = import_module("01_data_overview").load_data

RANDOM_STATE = 42


def candidate_models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate(name: str, y_true, proba, threshold: float = 0.5) -> dict:
    preds = (proba >= threshold).astype(int)
    return {
        "model": name,
        "roc_auc": round(roc_auc_score(y_true, proba), 3),
        "accuracy": round(accuracy_score(y_true, preds), 3),
        "precision": round(precision_score(y_true, preds, zero_division=0), 3),
        "recall": round(recall_score(y_true, preds, zero_division=0), 3),
        "f1": round(f1_score(y_true, preds, zero_division=0), 3),
    }


def best_threshold(y_true, proba) -> float:
    """Pick the threshold that maximises F1 for the churn class."""
    grid = np.arange(0.1, 0.9, 0.01)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def main() -> None:
    data = load_data()
    features, target = features_module.build_features(data)
    X_train, X_test, y_train, y_test = features_module.split(features, target)

    results: list[dict] = []
    fitted: dict[str, object] = {}

    for name, model in candidate_models().items():
        pipe = features_module.make_pipeline(model, features).fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        results.append(evaluate(name, y_test, proba))

    table = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    print(table.to_string(index=False), "\n")

    champion = table.iloc[0]["model"]
    pipe = fitted[champion]
    proba = pipe.predict_proba(X_test)[:, 1]
    threshold = best_threshold(y_test, proba)

    print(f"Champion model: {champion}")
    print(f"Best F1 threshold: {threshold:.2f}")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, (proba >= threshold).astype(int)))


if __name__ == "__main__":
    main()
