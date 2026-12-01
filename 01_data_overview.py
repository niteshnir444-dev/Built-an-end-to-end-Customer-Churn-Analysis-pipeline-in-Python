"""Step 1 — Load the data and audit it before touching a single model.

Run:  python 01_data_overview.py
"""
from __future__ import annotations

import pandas as pd

DATA_PATH = "data/telco_churn.csv"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and return a tidy DataFrame."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["churn_flag"] = (df["churn"] == "Yes").astype(int)
    return df


def profile(df: pd.DataFrame) -> None:
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Overall churn rate: {df['churn_flag'].mean():.1%}\n")

    print("Missing values (top 10)")
    print(df.isna().sum().sort_values(ascending=False).head(10), "\n")

    print("Numeric summary")
    print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2), "\n")

    print("Categorical cardinality")
    cats = df.select_dtypes(include="object").nunique().sort_values(ascending=False)
    print(cats, "\n")

    print("First five rows")
    print(df.head())


if __name__ == "__main__":
    data = load_data()
    profile(data)
