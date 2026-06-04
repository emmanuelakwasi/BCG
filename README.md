# PowerCo Customer Churn Prediction
### BCG X Data Science Virtual Experience — End-to-End ML Pipeline

---

## Overview

This project tackles a real-world business challenge for **PowerCo**, a major European utility company facing rising customer attrition. The core question driving the analysis:

> **"Is customer churn at PowerCo primarily driven by price sensitivity?"**

Using a full data science pipeline — from raw data ingestion through exploratory analysis, feature engineering, and machine learning — this project uncovers the true drivers of churn and delivers a predictive model to identify at-risk customers before they leave.

---

## Business Context

PowerCo serves thousands of small and medium-sized enterprises (SMEs) in the energy sector. With deregulation opening the market to competitors, customer retention has become a critical priority. The hypothesis from leadership was that customers churn because of price dissatisfaction — and the goal was to test that hypothesis with data.

**The finding was surprising:** Price sensitivity is a weak driver of churn. Financial margins and consumption patterns tell a far more powerful story.

---

## Project Structure

```
BCG X/
├── Task 2 - Model Answer - EDA (2).ipynb           # Exploratory Data Analysis
├── Task 3 - feature_engineering.ipynb              # Feature Engineering (initial)
├── Task 3 - Model - Feature Engineering (1).ipynb  # Advanced Feature Engineering
├── Task 4 - Model - Modeling.ipynb                 # Model Training & Evaluation
├── client_data.csv                                  # Customer records (14,606 rows)
├── price_data.csv                                   # Monthly pricing data (193,002 rows)
├── clean_data_after_eda.csv                         # Post-EDA cleaned dataset
├── data_for_predictions.csv                         # Final engineered dataset (61 features)
└── PowerCo_SME_Executive_Summary.pptx              # Executive summary presentation
```

---

## Pipeline Breakdown

### Task 2 — Exploratory Data Analysis

**Goal:** Understand the raw data, identify patterns, and surface early signals.

**Key Findings:**
- Dataset contains **14,606 customers** with a **9.7% churn rate** (heavily imbalanced)
- Consumption variables (12-month, gas, last month) are highly right-skewed — log transformation required
- Customers on gas contracts churn **2% less** than electricity-only customers
- Customers with missing sales channel data show a **7.6% churn rate**
- Significant outliers detected across consumption and financial metrics

**Visualizations produced:**
- Churn distribution by sales channel
- Subscription tenure vs. churn rate
- Price forecast distributions
- Consumption skewness plots

---

### Task 3 — Feature Engineering

**Goal:** Transform 26 raw features into 61 meaningful predictors that capture price sensitivity, tenure, and consumption behavior.

**Features Engineered:**

| Category | Features Created |
|---|---|
| **Price Sensitivity** | Off-peak vs. peak price differences; Dec-to-Jan price shifts; max monthly price changes |
| **Temporal Engagement** | Tenure (years & months); months to contract end; months since modification/renewal |
| **Log Transformations** | Applied to all skewed consumption and forecast variables |
| **Binary Flags** | `has_gas` indicator |
| **One-Hot Encoding** | Sales channels and origin categories (rare categories removed) |

**Hypothesis tested through feature engineering:** If price features rank highly in the model, price sensitivity drives churn. If not — something deeper is at play.

---

### Task 4 — Modeling & Evaluation

**Algorithm:** Random Forest Classifier (1,000 estimators)

**Why Random Forest?**
- Handles non-linear relationships without feature scaling
- Robust to outliers
- Naturally resistant to overfitting via bagging
- Provides feature importance scores for business interpretation

**Train/Test Split:** 75% / 25% (stratified to maintain class balance)

**Model Performance:**

| Metric | Score |
|---|---|
| Accuracy | 90.36% |
| Precision | 81.82% |
| Recall | 4.92% |
| True Positives (churners caught) | 18 of 366 |
| False Negatives (churners missed) | 348 |

> **Note on accuracy:** The 90% accuracy is misleading — a model that predicts "no churn" for everyone would score similarly given the 90/10 class split. Recall is the critical metric here, and at 4.92%, the model misses ~95% of actual churners. This points to a feature gap rather than a model selection issue.

---

## Key Findings

### Churn is NOT primarily price-driven

Price sensitivity features (off-peak/peak differences, monthly price changes) ranked in the **middle-to-lower half** of feature importance. The top drivers of churn were:

| Rank | Feature | Category |
|---|---|---|
| 1 | Net margin | Financial |
| 2 | 12-month consumption | Engagement |
| 3 | Margin on power subscription | Financial |
| 4 | Months active | Tenure |
| 5 | Tenure (years) | Tenure |
| 6 | Months since contract modification | Contract |
| 7+ | Price difference features | Pricing |

### The 4-Month Inflection Point

Customers in their first **4 months** churn at a rate of **12.7%** — nearly double the average. Past that milestone, churn drops significantly. This is the highest-leverage retention window.

| Tenure | Churn Rate |
|---|---|
| < 4 months | 12.7% |
| 4+ months | ~5–8% |

### Multi-product customers are stickier

Customers with both electricity and gas contracts churn **2% less** on average — a meaningful signal for cross-sell strategies.

---

## Recommendations

1. **Reframe the retention strategy** away from price discounts — margins and consumption are better signals than pricing sensitivity
2. **Target early-tenure customers** (< 4 months) with proactive onboarding and engagement programs
3. **Cross-sell gas contracts** to electricity-only customers to increase switching costs
4. **Improve model recall** by collecting richer behavioral signals: customer support history, complaint frequency, payment behavior, competitive offer exposure
5. **Address class imbalance** with SMOTE oversampling, class-weight tuning, or threshold calibration
6. **Explore gradient boosting** (XGBoost, LightGBM) as an alternative to further improve recall

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| Pandas & NumPy | Data wrangling |
| Matplotlib & Seaborn | Visualization |
| Scikit-learn | ML modeling and evaluation |
| Jupyter Notebooks | Analysis and presentation |

---

## Dataset Summary

| Dataset | Rows | Key Variables |
|---|---|---|
| `client_data.csv` | 14,606 | Consumption, margins, contract dates, pricing forecasts, churn label |
| `price_data.csv` | 193,002 | Monthly off-peak, peak, and mid-peak prices (variable + fixed) per customer |
| `data_for_predictions.csv` | 14,606 | 61 engineered features ready for modeling |

---

## Results Summary

Starting from a business hypothesis, this project:

- Ran a full exploratory analysis across **207,608 total data records**
- Engineered **35+ new features** from raw dates, prices, and categorical variables
- Trained a Random Forest model with **90% accuracy** and **81% precision**
- Identified that **financial margins and consumption depth — not price — drive churn**
- Delivered actionable retention intelligence for the first 4 months of a customer relationship

---

## Author

**Emmanuel Akwasi**
BCG X Data Science Virtual Experience | 2026
