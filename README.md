# Customer Churn Analysis: From Raw Data to Retention Strategy

An end-to-end data analytics and machine learning project that finds **why telecom customers leave**, **predicts who will leave next**, and **estimates how much revenue is at risk**.

![Churn Dashboard](images/churn_dashboard.png)<img width="2400" height="1500" alt="churn_dashboard" src="https://github.com/user-attachments/assets/35f1c45c-19d2-4cfb-b806-c510fa4783a8" />


---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Dataset](#dataset)
4. [Project Structure](#project-structure)
5. [Tech Stack](#tech-stack)
6. [Setup and Run](#setup-and-run)
7. [Methodology](#methodology)
8. [Key Findings](#key-findings)
9. [Model Results](#model-results)
10. [Business Impact](#business-impact)
11. [Retention Recommendations](#retention-recommendations)
12. [Limitations](#limitations)
13. [Future Improvements](#future-improvements)
14. [Author](#author)

---

## Project Overview

Customer churn means a customer cancels their subscription. For subscription businesses such as telecom, keeping an existing customer costs far less than winning a new one.

This project follows a complete analytics workflow:

**Load → Audit → Explore → Engineer features → Model → Turn scores into money → Recommend actions**

## Business Problem

The business wants answers to four questions:

1. What is the overall churn rate?
2. Which customer groups churn the most?
3. Can we predict which customers are likely to leave?
4. How much revenue is at risk, and where should the retention team focus first?

## Dataset

| Property | Value |
| --- | --- |
| File | `data/telco_churn.csv` |
| Rows | 5,000 customers |
| Columns | 21 |
| Target | `churn` (Yes / No) |
| Churn rate | 26.5% |
| Nature | Synthetic but realistic (no external download needed) |

### Data dictionary

| Column | Type | Description |
| --- | --- | --- |
| `customerID` | text | Unique ID (dropped before modelling) |
| `gender` | text | Male / Female |
| `seniorCitizen` | int | 1 = senior citizen |
| `partner`, `dependents` | text | Yes / No |
| `tenure` | int | Months with the company (0 to 72) |
| `phoneService`, `multipleLines` | text | Yes / No / No phone service |
| `internetService` | text | DSL / Fiber optic / None |
| `onlineSecurity`, `onlineBackup`, `deviceProtection`, `techSupport`, `streamingTV`, `streamingMovies` | text | Yes / No / No internet service |
| `contract` | text | Month-to-month / One year / Two year |
| `paperlessBilling` | text | Yes / No |
| `paymentMethod` | text | 4 payment methods |
| `monthlyCharges` | float | Current monthly bill |
| `totalCharges` | float | Total billed so far |
| `churn` | text | **Target**: Yes / No |

## Project Structure

```
customer-churn-analysis/
├── data/
│   └── telco_churn.csv            # Dataset (5,000 rows)
├── images/
│   └── churn_dashboard.png        # Dashboard shown above
├── churn_analysis.ipynb           # Full walkthrough in one notebook (start here)
├── 01_data_overview.py            # Load, clean, and profile the data
├── 02_exploratory_analysis.py     # Churn drivers and saved charts
├── 03_feature_engineering.py      # Encoding, scaling, train/test split
├── 04_model_training.py           # Train and compare 3 models, tune threshold
├── 05_business_insights.py        # Score customers and rank revenue at risk
├── requirements.txt
└── README.md
```

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `01_data_overview.py` | Loads the CSV, converts `totalCharges` to numbers (fills blanks with monthly charge × tenure), creates `churn_flag`, and prints a data audit. |
| 2 | `02_exploratory_analysis.py` | Calculates churn rate by contract, internet service, payment method, tech support and tenure band. Saves charts to `charts/`. |
| 3 | `03_feature_engineering.py` | Scales numeric columns, one-hot encodes categories, and makes an 80/20 stratified split. |
| 4 | `04_model_training.py` | Trains Logistic Regression, Random Forest and Gradient Boosting, compares them, and finds the best decision threshold. |
| 5 | `05_business_insights.py` | Scores every customer, calculates expected annual loss, assigns risk tiers, and saves `outputs/at_risk_customers.csv`. |

## Tech Stack

- **Language:** Python 3.11
- **Data:** pandas, NumPy
- **Visualisation:** matplotlib, seaborn
- **Machine learning:** scikit-learn
- **Environment:** Jupyter Notebook

## Setup and Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/customer-churn-analysis.git
cd customer-churn-analysis

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Run the scripts in order:

```bash
python 01_data_overview.py
python 02_exploratory_analysis.py   # writes charts/*.png
python 03_feature_engineering.py
python 04_model_training.py         # prints model comparison table
python 05_business_insights.py      # writes outputs/at_risk_customers.csv
```

Or open the notebook:

```bash
jupyter notebook churn_analysis.ipynb
```

## Methodology

### 1. Data cleaning
- `totalCharges` is converted to numeric. Blank values are filled with `monthlyCharges × tenure`.
- The target `churn` is converted to a 0/1 column called `churn_flag`.
- The text value `None` in `internetService` is kept as a real category (read with `keep_default_na=False`), not treated as missing.

### 2. Exploratory data analysis
Churn rate is compared across contract type, internet service, payment method, tech support and tenure bands. A correlation heatmap checks numeric features.

### 3. Feature engineering
- `customerID` and the target columns are dropped from the features.
- Numeric columns use `StandardScaler`. Categorical columns use `OneHotEncoder(handle_unknown="ignore")`.
- Everything sits inside a scikit-learn `Pipeline`, so scaling and encoding are fitted only on training data. This prevents data leakage.
- The split is 80% train and 20% test, with `stratify=y` so both sets keep the same churn ratio. `random_state=42` makes results reproducible.

### 4. Modelling
Three models are compared on the same test set:

- **Logistic Regression** (`class_weight="balanced"`)
- **Random Forest** (400 trees)
- **Gradient Boosting**

Only 26.5% of customers churn, so `class_weight="balanced"` stops the model from ignoring the churn class. The decision threshold is then tuned to maximise the F1 score for churners instead of using the default 0.5.

### 5. Business value
For every customer:

```
expected_annual_loss = churn_probability × monthlyCharges × 12
```

Customers are grouped into risk tiers: **Low** (below 0.3), **Medium** (0.3 to 0.6) and **High** (above 0.6).

## Key Findings

| Segment | Churn rate |
| --- | --- |
| Month-to-month contract | **40.9%** |
| One-year contract | 12.3% |
| Two-year contract | 6.2% |
| Tenure 0 to 6 months | **46.7%** |
| Tenure 49 to 72 months | 10.0% |
| Fiber optic internet | **37.1%** |
| DSL internet | 23.0% |
| No internet service | 11.0% |
| No tech support | **34.6%** |
| Has tech support | 24.7% |
| Electronic check payment | **28.9%** |
| Credit card (automatic) | 23.4% |

**In short:**
- Month-to-month customers churn about **6.6× more** than two-year customers.
- The first year is the riskiest period, and risk falls steadily with tenure.
- Fiber-optic customers pay the most and leave the most, which suggests a price-versus-value gap.
- Customers with tech support churn noticeably less.
- Electronic-check payers churn more than customers on automatic payments.

## Model Results

Evaluated on the 1,000-customer test set.

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| **Logistic Regression** | **0.858** | 0.780 | 0.562 | **0.774** | **0.651** |
| Gradient Boosting | 0.849 | 0.816 | 0.700 | 0.536 | 0.607 |
| Random Forest | 0.836 | 0.797 | 0.660 | 0.483 | 0.558 |

*(Metrics above use the default 0.5 threshold.)*

**Champion model: Logistic Regression.** It has the best ROC-AUC and finds the most churners (recall 77%). It is also simple and easy to explain to business teams.

**Threshold tuning:** the best F1 threshold is **0.64**. At that threshold the confusion matrix is:

| | Predicted stay | Predicted churn |
| --- | --- | --- |
| **Actually stayed** | 652 | 83 |
| **Actually churned** | 88 | 177 |

This gives about **68% precision and 67% recall** for the churn class.

> Accuracy alone is misleading here. A model that predicts "no churn" for everyone would score about 73.5% accuracy but catch zero churners. That is why ROC-AUC, recall and F1 are used.

## Business Impact

All 5,000 customers were scored with the Logistic Regression model.

| Risk tier | Customers | Expected 12-month loss |
| --- | --- | --- |
| Low | 2,289 | $215K |
| Medium | 1,173 | $462K |
| **High** | **1,538** | **$1.24M** |
| **Total** | **5,000** | **$1.91M** |

The High-risk tier is about 31% of customers but about **65% of the revenue at risk**. This is where the retention team should start. The ranked list is saved in `outputs/at_risk_customers.csv`.

## Retention Recommendations

1. **Move month-to-month, high-risk customers to annual plans** with a loyalty discount.
2. **Run onboarding check-ins in months 1 to 3**, especially for new fiber-optic signups.
3. **Bundle tech support and online security**, because both are linked to lower churn.
4. **Encourage automatic payment** to replace electronic checks.
5. **Review fiber-optic pricing** against the value customers feel they receive.

## Limitations

- The dataset is **synthetic**, so real-world results may differ.
- Customers in step 5 are scored with a model that was partly trained on them, so the revenue-at-risk figure is an **estimate** and slightly optimistic.
- Revenue at risk uses monthly charges only. It ignores discounts, retention costs and customer lifetime value.
- The analysis shows association, not proof of cause. For example, offering tech support may not by itself reduce churn.

## Future Improvements

- Add hyperparameter tuning with cross-validation
- Add feature importance and ROC curve plots
- Calibrate probabilities and score only held-out customers
- Include retention cost to calculate expected ROI per customer
- Build an interactive dashboard (Streamlit, Power BI or Tableau)
- Test on a real public telecom churn dataset

## Author

**Nitesh**
B.Tech Computer Science & Engineering, Maulana Abul Kalam Azad University of Technology (MAKAUT)
GitHub: [your-username](https://github.com/your-username) · LinkedIn: [your-profile](https://linkedin.com/in/your-profile)

If you found this project useful, please give it a ⭐
