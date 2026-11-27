"""Streamlit dashboard. Run: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st
from utils import *

st.set_page_config(page_title="Churn Prediction", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("outputs/churn_model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("outputs/cleaned_data.csv")


def predict(df, bundle):
    X = add_features(clean_data(df, drop_duplicates=False))[RAW_FEATURES + ENGINEERED]
    return bundle["pipeline"].predict_proba(X)[:, 1]


ACTIONS = {
    "High Risk": "Contact within a week, resolve failed payments and open tickets.",
    "Medium Risk": "Send engagement offers and suggest auto-save or a savings goal.",
    "Low Risk": "Continue regular engagement.",
}

bundle = load_model()
data = load_data()

st.title("FinTech Savings Account Dormancy & Churn Prediction")
tab1, tab2, tab3 = st.tabs(["Dashboard", "Single customer", "Bulk upload"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(data):,}")
    c2.metric("Churn rate", f"{data[TARGET].mean():.2%}")
    c3.metric("Model", bundle["name"])
    group = st.selectbox("Churn rate (%) by", CAT_COLS + [
        "failed_payments_6m", "support_tickets_6m", "auto_save_enabled", "has_savings_goal"])
    st.bar_chart(data.groupby(group)[TARGET].mean() * 100)
    st.subheader("Model insights")
    st.image("outputs/07_feature_importance.png")
    st.image("outputs/06_confusion_matrix.png")

with tab2:
    with st.form("customer"):
        a, b, c = st.columns(3)
        row = {}
        for col, name in zip([a, b, c, a], CAT_COLS):
            row[name] = col.selectbox(name, sorted(data[name].dropna().unique()))
        row["age"] = a.number_input("Age", 18, 100, 35)
        row["annual_income_inr"] = b.number_input("Annual income (INR)", 0.0, value=52000.0)
        row["monthly_spend_inr"] = c.number_input("Monthly spend (INR)", 0.0, value=700.0)
        row["average_balance_inr"] = a.number_input("Average balance (INR)", 0.0, value=7400.0)
        row["account_tenure_months"] = b.number_input("Tenure (months)", 1, 72, 36)
        row["monthly_transactions"] = c.number_input("Monthly transactions", 0, 50, 7)
        row["failed_payments_6m"] = a.number_input("Failed payments (6 months)", 0, 20, 0)
        row["support_tickets_6m"] = b.number_input("Support tickets (6 months)", 0, 20, 0)
        row["days_since_last_login"] = c.number_input("Days since last login", 0, 365, 9)
        row["has_savings_goal"] = int(a.checkbox("Has savings goal"))
        row["auto_save_enabled"] = int(b.checkbox("Auto-save enabled"))
        go = st.form_submit_button("Predict")
    if go:
        if row["annual_income_inr"] <= 0:
            st.error("Annual income must be greater than 0.")
        else:
            prob = float(predict(pd.DataFrame([row]), bundle)[0])
            label = risk_label(prob, bundle["high_cut"], bundle["medium_cut"])
            st.metric("Churn risk score", f"{prob:.1%}")
            show = {"High Risk": st.error, "Medium Risk": st.warning, "Low Risk": st.success}
            show[label](f"{label}: {ACTIONS[label]}")
            st.caption("The score ranks customers by risk. It is not an exact probability, "
                       "because the model uses class weights.")

with tab3:
    st.write("Upload a CSV with these columns:", ", ".join(RAW_FEATURES))
    file = st.file_uploader("CSV file", type="csv")
    if file:
        up = pd.read_csv(file)
        missing = [c for c in RAW_FEATURES if c not in up.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        elif up.empty:
            st.error("The file has no rows.")
        else:
            probs = predict(up, bundle)
            up["churn_score"] = probs.round(4)
            up["risk_category"] = [
                risk_label(p, bundle["high_cut"], bundle["medium_cut"]) for p in probs]
            st.dataframe(up.head(500))
            st.download_button("Download results", up.to_csv(index=False), "predictions.csv")
