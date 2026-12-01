"""Step 5 — Score every customer and rank retention value in money.

Run:  python 05_business_insights.py
Writes outputs/at_risk_customers.csv and prints the retention playbook.
"""
from __future__ import annotations

import os
from importlib import import_module

import pandas as pd
from sklearn.linear_model import LogisticRegression

features_module = import_module("03_feature_engineering")
load_data = import_module("01_data_overview").load_data

OUT = "outputs"
HORIZON_MONTHS = 12


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    features, target = features_module.build_features(df)
    X_train, X_test, y_train, y_test = features_module.split(features, target)

    model = features_module.make_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"), features
    ).fit(X_train, y_train)

    df["churn_probability"] = model.predict_proba(features)[:, 1].round(3)
    df["expected_annual_loss"] = (df["churn_probability"] * df["MonthlyCharges"] * HORIZON_MONTHS).round(2)
    df["risk_tier"] = pd.cut(
        df["churn_probability"], bins=[0, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"]
    )

    at_risk = df.sort_values("expected_annual_loss", ascending=False)
    at_risk.to_csv(f"{OUT}/at_risk_customers.csv", index=False)

    total = df["expected_annual_loss"].sum()
    print(f"Customers scored: {len(df):,}")
    print(f"Expected revenue at risk (12 mo): ${total:,.0f}\n")
    print("Exposure by risk tier")
    print(df.groupby("risk_tier", observed=True)["expected_annual_loss"].agg(["count", "sum"]).round(0))
    print("\nTop 10 customers by expected loss")
    print(at_risk[["customerID", "contract", "tenure", "MonthlyCharges", "churn_probability", "expected_annual_loss"]].head(10).to_string(index=False))
    print(f"\nSaved {OUT}/at_risk_customers.csv")

    print("\nRetention playbook")
    print("1. Move month-to-month, high-risk customers onto annual plans with a loyalty discount.")
    print("2. Offer onboarding check-ins in months 1-3 for fiber-optic signups.")
    print("3. Bundle tech support / online security - both cut churn materially.")
    print("4. Incentivise automatic payment to replace electronic checks.")


if __name__ == "__main__":
    main()
