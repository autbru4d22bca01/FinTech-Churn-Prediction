# FinTech Savings Account Dormancy and Customer Churn Prediction

Predicts whether a savings account customer will churn within 90 days (`churn_90d`).

## How to run
1. `pip install -r requirements.txt`
2. `python main.py` (cleaning, EDA, training; creates `outputs/`)
3. `streamlit run app.py`
4. `python mysql_store.py` (MySQL server must be running), then run `queries.sql`

## Files
- `FinTech_Churn.ipynb` - notebook version of main.py
- `main.py`, `utils.py` - pipeline
- `app.py` - Streamlit dashboard
- `mysql_store.py`, `queries.sql` - SQL database
- `Project_Report.docx` - report
