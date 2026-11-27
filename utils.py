"""Cleaning and feature functions shared by main.py and app.py."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "churn_90d"
CAT_COLS = ["region", "employment_type", "app_plan", "risk_segment"]
MONEY_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]
OTHER_NUM = ["age", "account_tenure_months", "monthly_transactions",
             "failed_payments_6m", "support_tickets_6m", "days_since_last_login",
             "has_savings_goal", "auto_save_enabled"]
ENGINEERED = ["spend_to_income", "balance_to_income", "friction_count"]
RAW_FEATURES = CAT_COLS + MONEY_COLS + OTHER_NUM


def clean_data(df, drop_duplicates=True):
    """Remove duplicates and mark impossible values as missing."""
    df = df.drop_duplicates().copy() if drop_duplicates else df.copy()
    df["age"] = df["age"].where(df["age"].between(18, 100))
    # 999 is a placeholder value, not a real number of days
    df["days_since_last_login"] = df["days_since_last_login"].where(
        df["days_since_last_login"] != 999)
    return df


def add_features(df):
    df = df.copy()
    monthly_income = df["annual_income_inr"] / 12
    df["spend_to_income"] = df["monthly_spend_inr"] / monthly_income
    df["balance_to_income"] = df["average_balance_inr"] / df["annual_income_inr"]
    df["friction_count"] = df["failed_payments_6m"].fillna(0) + df["support_tickets_6m"]
    return df


class IQRCapper(BaseEstimator, TransformerMixin):
    """Caps outliers at Q1 - 1.5*IQR and Q3 + 1.5*IQR (learnt from training data)."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.low_ = q1 - 1.5 * (q3 - q1)
        self.high_ = q3 + 1.5 * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


def risk_label(prob, high_cut, medium_cut):
    if prob >= high_cut:
        return "High Risk"
    if prob >= medium_cut:
        return "Medium Risk"
    return "Low Risk"
