"""Stores the cleaned data and predictions in MySQL. Run after main.py:
python mysql_store.py
"""
from getpass import getpass
import mysql.connector
import pandas as pd

DB = "fintech_churn"
user = input("MySQL user [root]: ") or "root"
password = input("MySQL password: ")getpass("MySQL password: ")
conn = mysql.connector.connect(host="localhost", user=user, password=password)
cur = conn.cursor()
cur.execute(f"CREATE DATABASE IF NOT EXISTS {DB}")
cur.execute(f"USE {DB}")


def sql_type(series):
    if pd.api.types.is_integer_dtype(series):
        return "INT"
    if pd.api.types.is_float_dtype(series):
        return "DOUBLE"
    return "VARCHAR(50)"


def load(table, path):
    df = pd.read_csv(path)
    cols = ", ".join(f"`{c}` {sql_type(df[c])}" for c in df.columns)
    cur.execute(f"DROP TABLE IF EXISTS {table}")
    cur.execute(f"CREATE TABLE {table} ({cols}, PRIMARY KEY (customer_id))")
    marks = ", ".join(["%s"] * len(df.columns))
    rows = df.astype(object).where(df.notna(), None).values.tolist()
    for i in range(0, len(rows), 5000):
        cur.executemany(f"INSERT INTO {table} VALUES ({marks})", rows[i:i + 5000])
        conn.commit()
    cur.execute(f"SELECT COUNT(*) FROM {table}")
    print(table, "rows:", cur.fetchone()[0])


load("customers_cleaned", "outputs/cleaned_data.csv")
load("churn_predictions", "outputs/customer_risk_predictions.csv")
conn.close()
