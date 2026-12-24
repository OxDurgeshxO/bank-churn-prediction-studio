# 🏦 Bank Churn Prediction Studio

[![Bank Churn CI](https://github.com/OxDurgeshxO/bank-churn-prediction-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/OxDurgeshxO/bank-churn-prediction-studio/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bank-churn-prediction-studio-mrl8whyxpnhkyfvfwmtqwq.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-Gradient%20Boosting-FF6600)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-green)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.870-success)

> **A Streamlit app that estimates which bank customers may leave, shows why with SHAP, and tests what a retention campaign could return. Learning project, not for real decisions about customers.**

**[Open the live demo](https://bank-churn-prediction-studio-mrl8whyxpnhkyfvfwmtqwq.streamlit.app/)**. It sleeps when nobody has used it for a while. If you see a sleep page, press the button to wake it; it may take a minute to start.

<p align="center">
  <img src="assets/img/roc_curves_comparison.png" alt="Multi-Model ROC Curves Comparison" width="48%" />
  <img src="assets/img/shap_summary.png" alt="SHAP Feature Attribution" width="48%" />
</p>

---

## 📌 Overview

- **Risk score**: enter one customer and get the estimated chance of leaving.
- **SHAP chart**: a bar chart of the 8 details that pushed that score up or down the most.
- **Retention suggestions**: simple hand-written rules, not learned from data.
- **ROI simulator**: tries out a retention campaign. It counts only contacted customers who were really going to leave, using the model's measured precision. Cost, customer value and success rate are assumptions you set.

---

## 🏗️ Architecture & Pipeline Flow

```
   10,000 Customer Records
                 │
                 ▼
┌─────────────────────────────────┐
│     Data Pipeline & Scaling     │
│  StandardScaler + OneHotEncoder │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│     Multi-Model Benchmark       │
│  XGBoost • Random Forest • SMOTE│
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Serialization & Explainability │
│  .joblib Pipeline + SHAP Engine │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│                      Streamlit App                      │
│  [1] Risk Score with SHAP Chart                         │
│  [2] Retention Campaign ROI Simulator                   │
│  [3] Data Charts (EDA)                                  │
│  [4] Model Results & Scores by Group                    │
└─────────────────────────────────────────────────────────┘
```

---

## 📊 Model Results

One stratified 80/20 split: five models trained on 8,000 customers, then scored on the same 2,000 test customers. Accuracy, precision, recall and F1 use the default 0.5 cut-off. Run `python churn_analysis.py` to reproduce every number.

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost | 0.865 | 0.868 | 0.718 | 86.85% | 0.786 | 0.486 | 0.601 |
| **Gradient Boosting** (shipped) | 0.862 | 0.870 | 0.723 | 87.05% | 0.789 | 0.496 | 0.609 |
| Random Forest (Balanced) | 0.859 | 0.864 | 0.701 | 82.25% | 0.548 | 0.725 | 0.624 |
| Random Forest (SMOTE) | 0.854 | 0.860 | 0.683 | 83.80% | 0.590 | 0.666 | 0.626 |
| Logistic Regression (Baseline) | 0.763 | 0.775 | 0.479 | 80.80% | 0.589 | 0.187 | 0.284 |

How to read this:
- **CV ROC-AUC** is the average of 5-fold cross-validation on the training customers. For Gradient Boosting the folds ranged from 0.842 to 0.876, so the 0.003 gap to XGBoost is noise. The two are level.
- Gradient Boosting was first picked for its higher test score, so 0.870 may be slightly optimistic.
- Accuracy is a weak measure here. Predicting that nobody leaves already scores 79.65%.

### Cut-off used in the app

The app flags a customer at **0.27** risk or more. That value gave the best F1 (balance of precision and recall) on held-out folds of the training data. The test customers were not used to choose it.

| Data | Customers | Flagged | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| Validation (training folds) | 8,000 | 1,884 | 0.582 | 0.672 |
| Test | 2,000 | 475 | 0.585 | 0.683 |

A real bank would set the cut-off from its own costs. F1 is used here because the campaign costs in the app are made-up examples.

## ⚖️ Limits and Fairness

The model uses gender, age and country, and it does not work equally well for everyone. Test customers, at the 0.27 cut-off:

| Group | Customers | Actually left | Precision | Recall | Stayed but flagged |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gender: Female | 930 | 25% | 0.59 | 0.72 | 16.5% |
| Gender: Male | 1,070 | 16% | 0.58 | 0.64 | 9.2% |
| Age: Under 35 | 744 | 7% | 0.42 | 0.20 | 2.0% |
| Age: 35 to 44 | 776 | 19% | 0.51 | 0.54 | 11.7% |
| Age: 45 to 59 | 380 | 49% | 0.64 | 0.92 | 49.2% |
| Age: 60 and over | 100 | 26% | 0.56 | 0.69 | 18.9% |
| Country: France | 1,021 | 17% | 0.58 | 0.61 | 9.1% |
| Country: Germany | 504 | 30% | 0.60 | 0.81 | 23.5% |
| Country: Spain | 475 | 17% | 0.57 | 0.62 | 9.4% |

- **Age has the largest gap.** The model finds 92% of leavers aged 45 to 59, but wrongly flags about half of those who stay. Under 35 it finds only 1 in 5 leavers.
- **Women** are wrongly flagged nearly twice as often as men, and **customers in Germany** about 2.5 times as often as those in France or Spain.
- These groups really did leave more often in this data, which explains part of the gap but does not make it fair. Some groups are small (the 60 and over group has 100 customers), so their scores are rough.
- Using gender, age or country to decide who gets an offer may be unlawful in some places. Get legal advice before any real use.

---

## 🔍 Key Behavioral Insights (EDA)

1. **Age Inflection**: Churn probability rises sharply between ages **45–60**.
2. **Product Paradox**: Customers with **2 products** demonstrate the highest retention (only ~8% churn), whereas holding **3 or 4 products** is linked to churn above **80%** (only 326 customers hold 3 or 4).
3. **Regional Sensitivity**: German branch customers exhibit roughly double the baseline churn rate (~32%) compared to France and Spain (~16%).

These are patterns in the data. They do not show what causes customers to leave.

---

## 🚀 Quickstart & Local Setup

### 1. Clone & Setup Virtual Environment
```bash
git clone https://github.com/OxDurgeshxO/bank-churn-prediction-studio.git
cd bank-churn-prediction-studio

python -m venv .venv
# On Windows
.\.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Pipeline & Launch Studio
```bash
# Execute ML pipeline, serialize artifacts, and generate charts
python churn_analysis.py

# Launch interactive Streamlit studio
streamlit run app.py
```

---

## 📂 Repository Structure

```
├── Bank_Churn_Classification_Dataset.csv # 10,000 customer banking records
├── app.py                                # Streamlit app (4 tabs)
├── churn_analysis.py                     # Offline ML pipeline & SHAP serialization
├── models/
│   ├── bank_churn_pipeline.joblib        # Serialized preprocessor + Gradient Boosting
│   ├── shap_explainer.joblib             # Serialized SHAP TreeExplainer
│   ├── feature_names.joblib              # Transformed column metadata
│   └── metrics.json                      # All scores shown in the app
├── assets/img/
│   ├── roc_curves_comparison.png         # ROC curves of all five models
│   ├── confusion_matrix.png              # Shipped model at the app's cut-off
│   ├── shap_summary.png                  # Global SHAP summary
│   ├── eda_demographics.png              # Churn by country, products and age
│   └── correlation_heatmap.png           # Correlation between features
├── tests/                                # Checks predictions, scores and the app
├── requirements.txt                      # Project dependencies
└── README.md                             # Documentation
```

---

## 📚 Dataset Attribution & Provenance

| Attribute | Details |
| :--- | :--- |
| **File** | `Bank_Churn_Classification_Dataset.csv` |
| **Source** | **Unknown.** It has the same columns as the dataset widely shared as *Churn Modelling* / *Bank Customer Churn*, but the original publisher could not be confirmed, or whether the customers are real or invented. |
| **License** | **Unknown.** The MIT license in this repo covers the code only, not this file. |
| **Shape & Schema** | 10,000 rows × 11 columns: `CreditScore` (350–850), `Geography` (`France`: 5,014; `Germany`: 2,509; `Spain`: 2,477), `Gender` (`Male`: 5,457; `Female`: 4,543), `Age` (18–92), `Tenure` (0–10), `Balance` (0.00–250,898.09), `NumOfProducts` (1–4), `HasCrCard` (`0`/`1`), `IsActiveMember` (`0`/`1`), `EstimatedSalary` (11.58–199,992.48), and target `Churn` (`0` Retained: 7,963 / 79.63%; `1` Churned: 2,037 / 20.37%). |
| **Adaptations in Repo** | Non-predictive identifier fields (`RowNumber`, `CustomerId`, `Surname`) are omitted from the CSV (and defensively stripped in `churn_analysis.py` if supplied), and the binary attrition target is named `Churn`. |
| **Usage** | Provided for learning and portfolio demonstration only. |

---

## 👤 Author
**Durgesh**  
GitHub: [@OxDurgeshxO](https://github.com/OxDurgeshxO)
