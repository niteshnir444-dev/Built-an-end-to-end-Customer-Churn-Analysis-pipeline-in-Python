# Customer Churn — End-to-End Data Analyst Project

A complete, reproducible churn analysis for a subscription (telecom) business:
load → clean → explore → engineer features → model → translate into retention actions.

## What's inside

| File | Purpose |
| --- | --- |
| `churn_analysis.ipynb` | The full walkthrough as a notebook (start here) |
| `01_data_overview.py` | Load, audit, and profile the dataset |
| `02_exploratory_analysis.py` | Churn drivers, segment cuts, saved charts |
| `03_feature_engineering.py` | Cleaning, encoding, scaling, train/test split |
| `04_model_training.py` | Train + compare 3 models, ROC, importance, threshold tuning |
| `05_business_insights.py` | Score every customer and rank retention value |
| `data/telco_churn.csv` | 5,000 customer records, 21 columns |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python 01_data_overview.py
python 02_exploratory_analysis.py   # writes charts/ *.png
python 03_feature_engineering.py
python 04_model_training.py         # prints the model comparison table
python 05_business_insights.py      # writes outputs/at_risk_customers.csv
```

Or open the notebook: `jupyter notebook churn_analysis.ipynb`.

## Data dictionary

| Column | Type | Notes |
| --- | --- | --- |
| `customerID` | text | Unique id — drop before modelling |
| `gender` | text | Male / Female |
| `seniorCitizen` | int | 1 = senior |
| `partner`, `dependents` | text | Yes / No |
| `tenure` | int | Months with the company (0–72) |
| `phoneService`, `multipleLines` | text | Yes / No / No phone service |
| `internetService` | text | DSL / Fiber optic / None |
| `onlineSecurity`, `onlineBackup`, `deviceProtection`, `techSupport`, `streamingTV`, `streamingMovies` | text | Yes / No / No internet service |
| `contract` | text | Month-to-month / One year / Two year |
| `paperlessBilling` | text | Yes / No |
| `paymentMethod` | text | 4 methods |
| `monthlyCharges` | float | Current monthly bill |
| `totalCharges` | float | Lifetime billed amount |
| `churn` | text | **Target** — Yes / No |

## Headline findings

- Month-to-month contracts churn roughly **6× more** than two-year contracts.
- The first **12 months** are the highest-risk window; risk falls steadily with tenure.
- Fiber-optic customers pay the most and leave the most — a price/value gap.
- Customers with **tech support** or **online security** churn materially less.
- Electronic-check payers churn more than customers on automatic payments.

## Notes

The dataset is synthetic but statistically realistic (churn ~26.5%), so every number in the
notebook is reproducible without external downloads.
