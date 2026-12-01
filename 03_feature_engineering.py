"""Step 3 — Clean, encode, and split the data for modelling.

Run:  python 03_feature_engineering.py
"""
from __future__ import annotations

from importlib import import_module

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

load_data = import_module("01_data_overview").load_data

RANDOM_STATE = 42
ID_AND_TARGET = ["customerID", "churn", "churn_flag"]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=ID_AND_TARGET)
    y = df["churn_flag"]
    return X, y


def split(X: pd.DataFrame, y: pd.Series):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numbers, one-hot encode categories. One object reused by every model."""
    numeric = X.select_dtypes(exclude="object").columns.tolist()
    categorical = X.select_dtypes(include="object").columns.tolist()
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def make_pipeline(model, X: pd.DataFrame) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])


if __name__ == "__main__":
    data = load_data()
    features, target = build_features(data)
    X_train, X_test, y_train, y_test = split(features, target)
    print(f"Train: {X_train.shape}   Test: {X_test.shape}")
    print(f"Train churn rate: {y_train.mean():.1%}   Test churn rate: {y_test.mean():.1%}")
    pre = build_preprocessor(features)
    print("Numeric columns:", pre.transformers[0][2])
    print("Categorical columns:", pre.transformers[1][2])
