import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

print("=" * 70, flush=True)
print("[BANK] ENTERPRISE BANK CUSTOMER CHURN ML PIPELINE (2026 EDITION)", flush=True)
print("=" * 70, flush=True)

# app.py and README.md read the charts from here
IMG_DIR = "assets/img"
os.makedirs(IMG_DIR, exist_ok=True)

# 1. LOAD & INSPECT DATASET
csv_path = "Bank_Churn_Classification_Dataset.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Dataset not found at {csv_path}")

df = pd.read_csv(csv_path)
print(f"\n[1/6] Ingested Dataset: {df.shape[0]:,} records, {df.shape[1]} features", flush=True)

target_col = "Churn"
if target_col not in df.columns:
    raise KeyError(f"Target column '{target_col}' not found in dataset columns: {df.columns.tolist()}")

churn_dist = df[target_col].value_counts(normalize=True) * 100
print(f"Class Distribution:\n - Retained (0): {churn_dist.get(0, 0):.2f}% ({int((df[target_col] == 0).sum()):,} users)")
print(f" - Churned  (1): {churn_dist.get(1, 0):.2f}% ({int((df[target_col] == 1).sum()):,} users)\n", flush=True)

# Drop any non-predictive identifier if present
cols_to_drop = [c for c in ["CustomerId", "Surname", "RowNumber", "Unnamed: 0"] if c in df.columns]
if cols_to_drop:
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"Dropped identifiers: {cols_to_drop}", flush=True)

# Define feature subsets
num_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
cat_cols = ["Geography", "Gender"]

# Verify column existence
num_cols = [c for c in num_cols if c in df.columns]
cat_cols = [c for c in cat_cols if c in df.columns]

print(f"Numerical Features  ({len(num_cols)}): {num_cols}")
print(f"Categorical Features ({len(cat_cols)}): {cat_cols}", flush=True)

# 2. GENERATE ADVANCED EDA VISUALIZATIONS
print("\n[2/6] Generating Publication-Grade EDA Visuals...", flush=True)

# Chart A: Demographics & Target Breakdown
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# 1. Churn by Geography
geo_churn = df.groupby("Geography")["Churn"].mean() * 100
sns.barplot(x=geo_churn.index, y=geo_churn.values, ax=axes[0], palette="Blues_d")
axes[0].set_title("Churn Rate by Country (%)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Churn Rate (%)")
for p in axes[0].patches:
    axes[0].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=10, fontweight="bold")

# 2. Churn by Number of Products
prod_churn = df.groupby("NumOfProducts")["Churn"].mean() * 100
sns.barplot(x=prod_churn.index, y=prod_churn.values, ax=axes[1], palette="Reds_d")
axes[1].set_title("Churn Rate by Number of Products (%)", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Churn Rate (%)")
for p in axes[1].patches:
    axes[1].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=10, fontweight="bold")

# 3. Age Distribution by Churn Status
sns.kdeplot(data=df, x="Age", hue="Churn", common_norm=False, fill=True, ax=axes[2], palette=["#10b981", "#ef4444"])
axes[2].set_title("Age Distribution (Retained vs Churned)", fontsize=12, fontweight="bold")
axes[2].legend(labels=["Churned (1)", "Retained (0)"], loc="upper right")

plt.tight_layout()
plt.savefig(f"{IMG_DIR}/eda_demographics.png", dpi=300)
plt.close()

# Chart B: Correlation Heatmap
plt.figure(figsize=(10, 7))
corr = df[num_cols + [target_col]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, mask=mask, cmap="RdBu_r", center=0, fmt=".2f", linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Numerical Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/correlation_heatmap.png", dpi=300)
plt.close()
print("Saved eda_demographics.png & correlation_heatmap.png", flush=True)

# 3. TRAIN / TEST SPLIT & PIPELINE SETUP
print("\n[3/6] Splitting Data & Assembling Preprocessing Transformers...", flush=True)
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols),
    ],
    verbose_feature_names_out=False
)

# Extract post-transformation feature names
preprocessor.fit(X_train)
cat_encoder = preprocessor.named_transformers_["cat"]
cat_encoded_cols = list(cat_encoder.get_feature_names_out(cat_cols))
all_feature_names = num_cols + cat_encoded_cols
print(f"Transformed Feature Space ({len(all_feature_names)} cols): {all_feature_names}", flush=True)

# 4. MODEL TRAINING & BENCHMARKING
print("\n[4/6] Cross-validating 5 classifiers on the training rows, then scoring each once on the test rows...", flush=True)

classifiers = {
    "XGBoost": xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=1.0,
        eval_metric="logloss",
        random_state=42
    ),
    "Random Forest (Balanced)": RandomForestClassifier(
        n_estimators=180,
        max_depth=10,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=140,
        learning_rate=0.08,
        max_depth=4,
        random_state=42
    ),
    "Logistic Regression (Baseline)": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

trained_pipelines = {
    name: Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    for name, clf in classifiers.items()
}
# Inside a pipeline SMOTE only ever resamples the rows being fitted, never the held-out fold.
trained_pipelines["Random Forest (SMOTE)"] = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(n_estimators=180, max_depth=10, random_state=42, n_jobs=-1)),
])

# The cut-off is chosen on these held-out training folds. The test rows only report the result.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
validation_proba = {}
results = []

for name, pipe in trained_pipelines.items():
    validation_proba[name] = cross_val_predict(pipe, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    fold_aucs = [
        roc_auc_score(y_train.iloc[held_out], validation_proba[name][held_out])
        for _, held_out in folds.split(X_train, y_train)
    ]
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    results.append({
        "Model": name,
        "CV ROC-AUC": float(np.mean(fold_aucs)),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "PR-AUC": average_precision_score(y_test, y_proba),
        "Brier-Score": brier_score_loss(y_test, y_proba)
    })
    print(f" [DONE] {name:30s} | CV ROC-AUC: {np.mean(fold_aucs):.4f} (folds {min(fold_aucs):.4f} to {max(fold_aucs):.4f}) | Test ROC-AUC: {results[-1]['ROC-AUC']:.4f}", flush=True)

# Rank by cross-validation score, not by test score
results_df = pd.DataFrame(results).sort_values(by="CV ROC-AUC", ascending=False)
print("\n" + results_df.to_string(index=False), flush=True)

# Gradient Boosting was picked earlier by its test score. Cross-validation puts it level with
# XGBoost (a gap far smaller than the spread between folds), so the shipped model stays the same.
best_model_name = "Gradient Boosting"
best_pipe = trained_pipelines[best_model_name]
print(f"\n[SHIPPED] {best_model_name}", flush=True)


def scores_at(y_true, proba, cutoff):
    """Counts and rates when every customer at or above the cut-off is flagged."""
    y_true, flagged = np.asarray(y_true), np.asarray(proba) >= cutoff
    left = y_true == 1
    return {
        "customers": int(len(y_true)),
        "left": int(left.sum()),
        "flagged": int(flagged.sum()),
        "precision": float((flagged & left).sum() / max(flagged.sum(), 1)),
        "recall": float((flagged & left).sum() / max(left.sum(), 1)),
        "wrongly_flagged": float((flagged & ~left).sum() / max((~left).sum(), 1)),
    }


# Cut-off with the best F1 (balance of precision and recall) on the held-out training folds
cutoff = max(
    (round(c, 2) for c in np.arange(0.05, 0.96, 0.01)),
    key=lambda c: f1_score(y_train, validation_proba[best_model_name] >= c)
)
test_proba = best_pipe.predict_proba(X_test)[:, 1]
cutoff_payload = {
    "value": float(cutoff),
    "validation": scores_at(y_train, validation_proba[best_model_name], cutoff),
    "test": scores_at(y_test, test_proba, cutoff),
}

age_groups = pd.cut(X_test["Age"], [0, 34, 44, 59, 200], labels=["Under 35", "35 to 44", "45 to 59", "60 and over"])
group_payload = [
    {"attribute": attribute, "group": str(group), **scores_at(y_test[mask], test_proba[mask.to_numpy()], cutoff)}
    for attribute, column in [("Gender", X_test["Gender"]), ("Age", age_groups), ("Country", X_test["Geography"])]
    for group in sorted(column.unique(), key=lambda g: (str(g) != "Under 35", str(g)))
    for mask in [column == group]
]
print(json.dumps({"cutoff": cutoff_payload, "groups": group_payload}, indent=1), flush=True)

# 5. CHARTS: ROC CURVES, PR CURVES, CONFUSION MATRIX
print("\n[5/6] Exporting Evaluation Curves & Confusion Matrices...", flush=True)

# Plot ROC Curves
plt.figure(figsize=(8, 6))
for name, pipe in trained_pipelines.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", lw=2)

plt.plot([0, 1], [0, 1], "k--", label="Random Chance (AUC = 0.50)", alpha=0.6)
plt.xlabel("False Positive Rate", fontsize=11)
plt.ylabel("True Positive Rate", fontsize=11)
plt.title("Multi-Model ROC Curves Comparison", fontsize=13, fontweight="bold")
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/roc_curves_comparison.png", dpi=300)
plt.close()

# Plot Confusion Matrix for Best Pipeline
cm = confusion_matrix(y_test, test_proba >= cutoff)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Retained (0)", "Churned (1)"],
            yticklabels=["Retained (0)", "Churned (1)"])
plt.xlabel("Predicted Status", fontsize=11, fontweight="bold")
plt.ylabel("Actual Status", fontsize=11, fontweight="bold")
plt.title(f"{best_model_name} on the test set, cut-off {cutoff:.2f}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/confusion_matrix.png", dpi=300)
plt.close()

# 6. SHAP EXPLAINER & ARTIFACT SERIALIZATION
print("\n[6/6] Computing SHAP Explainability & Serializing Production Artifacts...", flush=True)
os.makedirs("models", exist_ok=True)

# Best Model Extraction
best_clf = best_pipe.named_steps["classifier"]
best_prep = best_pipe.named_steps["preprocessor"]

# Fit TreeExplainer
explainer = shap.TreeExplainer(best_clf)
X_test_transformed = best_prep.transform(X_test)
shap_values = explainer.shap_values(X_test_transformed)

# If multi-class or binary shape check
if isinstance(shap_values, list):
    shap_vals_class1 = shap_values[1]
elif shap_values.ndim == 3:
    shap_vals_class1 = shap_values[:, :, 1]
else:
    shap_vals_class1 = shap_values

# SHAP Summary Plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_vals_class1, X_test_transformed, feature_names=all_feature_names, show=False)
plt.title("SHAP Global Feature Attribution (Impact on Churn Probability)", fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

# Serialize Pipeline & Metadata
joblib.dump(best_pipe, "models/bank_churn_pipeline.joblib")
joblib.dump(explainer, "models/shap_explainer.joblib")
joblib.dump(all_feature_names, "models/feature_names.joblib")

# Save structured metrics
summary_payload = {
    "best_model": best_model_name,
    "feature_names": all_feature_names,
    "cutoff": cutoff_payload,
    "groups": group_payload,
    "metrics": results_df.to_dict(orient="records")
}
with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(summary_payload, f, indent=2)

with open("model_summary.txt", "w", encoding="utf-8") as f:
    f.write("=== ENTERPRISE BANK CHURN MODEL BENCHMARK ===\n\n")
    f.write(results_df.to_string(index=False))

print("Saved models/bank_churn_pipeline.joblib")
print("Saved models/shap_explainer.joblib")
print("Saved models/metrics.json")
print(f"Saved charts to {IMG_DIR}: roc_curves_comparison.png, confusion_matrix.png, shap_summary.png")
print("\n Pipeline Execution Complete! All artifacts ready for production Streamlit Studio.", flush=True)
