"""Step 2 — Exploratory analysis: what separates churners from stayers?

Run:  python 02_exploratory_analysis.py
Saves charts into charts/.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from importlib import import_module  # noqa: E402

load_data = import_module("01_data_overview").load_data

sns.set_theme(style="whitegrid")
OUT = "charts"


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate, count, and share of base for each category in `column`."""
    grouped = df.groupby(column)["churn_flag"].agg(churn_rate="mean", customers="count")
    grouped["churn_rate"] = grouped["churn_rate"].round(4)
    return grouped.sort_values("churn_rate", ascending=False)


def tenure_bucket(months: int) -> str:
    if months <= 6:
        return "0-6 mo"
    if months <= 12:
        return "7-12 mo"
    if months <= 24:
        return "13-24 mo"
    if months <= 48:
        return "25-48 mo"
    return "49-72 mo"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    df["tenure_band"] = df["tenure"].apply(tenure_bucket)

    print(f"Overall churn rate: {df['churn_flag'].mean():.1%}\n")

    for column in ["contract", "internetService", "paymentMethod", "techSupport"]:
        print(f"Churn by {column}")
        print(churn_rate_by(df, column), "\n")

    print("Churn by tenure band")
    order = ["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]
    print(churn_rate_by(df, "tenure_band").reindex(order), "\n")

    # 1. Churn rate by contract
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=df, x="contract", y="churn_flag", ax=ax, errorbar=None)
    ax.set_title("Churn rate by contract type")
    ax.set_ylabel("Churn rate")
    fig.tight_layout()
    fig.savefig(f"{OUT}/churn_by_contract.png", dpi=140)

    # 2. Tenure distribution split by churn
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x="tenure", hue="churn", bins=24, multiple="stack", ax=ax)
    ax.set_title("Tenure distribution by churn")
    fig.tight_layout()
    fig.savefig(f"{OUT}/tenure_by_churn.png", dpi=140)

    # 3. Monthly charges vs churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="churn", fill=True, ax=ax)
    ax.set_title("Monthly charges by churn")
    fig.tight_layout()
    fig.savefig(f"{OUT}/charges_by_churn.png", dpi=140)

    # 4. Correlation heatmap
    numeric = df[["tenure", "MonthlyCharges", "TotalCharges", "seniorCitizen", "churn_flag"]]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation with churn")
    fig.tight_layout()
    fig.savefig(f"{OUT}/correlation.png", dpi=140)

    print(f"Saved {len(os.listdir(OUT))} charts to {OUT}/")


if __name__ == "__main__":
    main()
