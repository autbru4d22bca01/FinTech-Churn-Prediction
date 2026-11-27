USE fintech_churn;
SELECT COUNT(*) AS total_customers, AVG(churn_90d)*100 AS churn_pct FROM customers_cleaned;
SELECT region, COUNT(*) AS customers, AVG(churn_90d)*100 AS churn_pct FROM customers_cleaned GROUP BY region;
SELECT failed_payments_6m, AVG(churn_90d)*100 AS churn_pct FROM customers_cleaned GROUP BY failed_payments_6m ORDER BY 1;
SELECT risk_category, COUNT(*) AS customers, AVG(actual_churn)*100 AS actual_churn_pct FROM churn_predictions GROUP BY risk_category;
SELECT customer_id, churn_probability FROM churn_predictions WHERE risk_category='High Risk' ORDER BY churn_probability DESC LIMIT 20;
