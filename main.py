# %% [markdown]
# # FinTech Savings Account Dormancy and Customer Churn Prediction
# ## 1. Data collection
# %%
import json
from pathlib import Path
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from utils import *

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.show()
    plt.close()

raw = pd.read_csv("fintech_savings_dormancy.csv")
print("Shape:", raw.shape)
print(raw.head())
# %% [markdown]
# ## 2. Data cleaning
# %%
print("Missing values:\n", raw.isna().sum())
print("Duplicate rows:", raw.duplicated().sum())
print("Duplicate customer IDs:", raw["customer_id"].duplicated().sum())
print("Invalid ages:", (~raw["age"].between(18, 100)).sum())
print("Login days = 999:", (raw["days_since_last_login"] == 999).sum())

for col in MONEY_COLS + ["monthly_transactions", "days_since_last_login"]:
    q1, q3 = raw[col].quantile([0.25, 0.75])
    outside = (raw[col] < q1 - 1.5 * (q3 - q1)) | (raw[col] > q3 + 1.5 * (q3 - q1))
    print(f"IQR outliers in {col}: {outside.sum()}")

df = clean_data(raw)
# %% [markdown]
# Missing values are filled inside the model pipeline (median / most frequent),
# using training data only, so that no test information leaks into training.
# ## 3. Exploratory data analysis
# %%
print("Churn rate: {:.2%}".format(df[TARGET].mean()))
sns.countplot(data=df, x=TARGET)
plt.title("Churned (1) vs not churned (0)")
save_fig("01_class_balance.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, col in zip(axes.ravel(), CAT_COLS):
    (df.groupby(col)[TARGET].mean() * 100).sort_values().plot.barh(ax=ax)
    ax.set_title(f"Churn % by {col}")
    ax.set_ylabel("")
save_fig("02_churn_by_category.png")

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
cols = ["failed_payments_6m", "support_tickets_6m", "account_tenure_months",
        "days_since_last_login", "monthly_transactions", "average_balance_inr"]
for ax, col in zip(axes.ravel(), cols):
    sns.boxplot(data=df, x=TARGET, y=col, ax=ax, showfliers=False)
    ax.set_title(col)
save_fig("03_behaviour_vs_churn.png")

plt.figure(figsize=(10, 8))
sns.heatmap(df[MONEY_COLS + OTHER_NUM + [TARGET]].corr(), cmap="coolwarm", center=0,
            annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Correlation heatmap")
save_fig("04_correlation.png")
# %% [markdown]
# ## 4. Feature engineering and 5. Train-test split
# 20% is kept as the test set. A validation set is taken from the remaining 80%
# for model selection and threshold tuning.
# %%
data = add_features(df)
X = data[RAW_FEATURES + ENGINEERED]
y = data[TARGET]
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=42)
print("Train:", X_train.shape, "Validation:", X_val.shape, "Test:", X_test.shape)

preprocess = ColumnTransformer([
    ("money", Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("cap", IQRCapper()), ("scale", StandardScaler())]), MONEY_COLS),
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), OTHER_NUM + ENGINEERED),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
])
# %% [markdown]
# ## 6. Model development (class weights handle the 5% imbalance)
# %%
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1),
}

def evaluate(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred),
            "ROC_AUC": roc_auc_score(y_true, prob),
            "PR_AUC": average_precision_score(y_true, prob)}

fitted, rows = {}, {}
for name, model in models.items():
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    fitted[name] = pipe.fit(X_train, y_train)
    rows[name] = evaluate(y_val, pipe.predict_proba(X_val)[:, 1])
# %% [markdown]
# ## 7. Model evaluation (validation set, threshold 0.5)
# %%
results = pd.DataFrame(rows).T
print(results.round(4))
results.to_csv(OUT / "model_comparison.csv")
best_name = results["PR_AUC"].idxmax()
best = fitted[best_name]
print("Selected model (highest PR-AUC):", best_name)
# %% [markdown]
# ## 8. Threshold optimisation (validation set only)
# %%
val_prob = best.predict_proba(X_val)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_val, val_prob)
f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-9)
high_cut = float(thresholds[np.argmax(f1)])
# Medium band: the highest threshold that still catches at least 70% of churners
medium_cut = float(min(thresholds[recall[:-1] >= 0.70].max(), high_cut))
print(f"High-risk threshold: {high_cut:.3f}, Medium-risk threshold: {medium_cut:.3f}")

table = pd.DataFrame([{"threshold": t, **evaluate(y_val, val_prob, t)}
                      for t in [0.3, 0.4, 0.5, 0.6, 0.7, high_cut]])
print(table[["threshold", "Precision", "Recall", "F1"]].round(3).to_string(index=False))

plt.plot(thresholds, precision[:-1], label="Precision")
plt.plot(thresholds, recall[:-1], label="Recall")
plt.plot(thresholds, f1, label="F1")
plt.axvline(high_cut, color="black", ls="--", label="Chosen")
plt.xlabel("Threshold")
plt.legend()
save_fig("05_threshold.png")
# %% [markdown]
# ## Final test results (used once)
# %%
test_prob = best.predict_proba(X_test)[:, 1]
test_metrics = evaluate(y_test, test_prob, high_cut)
print({k: round(v, 4) for k, v in test_metrics.items()})
cm = confusion_matrix(y_test, (test_prob >= high_cut).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion matrix - {best_name}")
save_fig("06_confusion_matrix.png")
# %% [markdown]
# ## 9. Customer churn risk prediction
# %%
pred = data.loc[X_test.index, ["customer_id"] + RAW_FEATURES].copy()
pred["actual_churn"] = y_test
pred["churn_probability"] = test_prob.round(4)
pred["risk_category"] = [risk_label(p, high_cut, medium_cut) for p in test_prob]
pred.sort_values("churn_probability", ascending=False).to_csv(
    OUT / "customer_risk_predictions.csv", index=False)
bands = pred.groupby("risk_category")["actual_churn"].agg(["count", "sum", "mean"])
print(bands)
df.to_csv(OUT / "cleaned_data.csv", index=False)
# %% [markdown]
# ## 10. Business insights
# %%
imp = permutation_importance(best, X_val, y_val, scoring="average_precision",
                             n_repeats=5, random_state=42, n_jobs=1)
importance = pd.Series(imp.importances_mean, index=X_val.columns).sort_values(ascending=False)
print(importance.round(4).head(10))
importance.head(10)[::-1].plot.barh()
plt.title("Top factors (drop in PR-AUC when shuffled)")
save_fig("07_feature_importance.png")

for col in ["failed_payments_6m", "support_tickets_6m", "auto_save_enabled",
            "has_savings_goal", "app_plan", "risk_segment", "employment_type"]:
    print(df.groupby(col)[TARGET].agg(["count", "mean"]).round(4), "\n")
tenure = pd.cut(df["account_tenure_months"], [0, 6, 12, 24, 48, 72])
print(df.groupby(tenure, observed=True)[TARGET].agg(["count", "mean"]))
login = pd.cut(df["days_since_last_login"], [-1, 7, 14, 30, 60, 1000])
print(df.groupby(login, observed=True)[TARGET].agg(["count", "mean"]))
# %% [markdown]
# ## 11. Save the final model
# %%
joblib.dump({"pipeline": best, "name": best_name, "high_cut": high_cut,
             "medium_cut": medium_cut}, OUT / "churn_model.joblib", compress=3)
summary = {"model": best_name, "high_cut": high_cut, "medium_cut": medium_cut,
           "test": test_metrics, "confusion_matrix": cm.tolist(),
           "bands": bands.to_dict("index"), "importance": importance.head(8).to_dict()}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print("Done. Files are in the outputs folder.")
