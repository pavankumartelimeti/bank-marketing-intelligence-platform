# Resume & GitHub text (only claims that were implemented and measured)

## Project entry
**Bank Marketing Intelligence & Customer Conversion Platform** | Python, Pandas, MySQL, SQLAlchemy, Scikit-learn, FastAPI, Pydantic, Streamlit, Plotly, Pytest, Postman

- Analysed 45,211 real bank marketing contacts (UCI) with Pandas and 11 MySQL queries; found that previous-campaign success converts at 64.7% vs 9.2% for customers with no prior contact (11.7% overall) and that 30% of calls were made in May at a 6.7% conversion rate.
- Built leakage-free scikit-learn pipelines (call `duration` excluded as unknown pre-call) and compared Logistic Regression, Decision Tree and Random Forest with GridSearchCV and 5-fold stratified CV; selected Random Forest on CV ROC-AUC (test ROC-AUC 0.803, recall 0.55, precision 0.45 at a tuned threshold).
- Showed that targeting the top 20% of customers by predicted score captures 61.6% of subscribers on a held-out test set (4.3x lift in the top decile vs random contact).
- Deployed the model as a FastAPI service (/health, /predict) with Pydantic validation, logging and error handling; verified with 27 Pytest tests and a 15-request Postman/Newman collection (24 assertions).
- Developed a 4-page Streamlit dashboard (executive KPIs, customer analytics, model performance, live prediction) that consumes the API over HTTP.

## GitHub repository description (one line)
End-to-end ML project on real UCI Bank Marketing data: MySQL analysis, leakage-free model comparison, FastAPI prediction service, Streamlit dashboard, Pytest + Postman tests.

## Interview-safe talking points
- Why accuracy misleads here (88.3% for always "no") and why ROC-AUC / recall / F1 were used.
- Why `duration` was excluded and what it did to performance (honest, lower, deployable).
- Threshold chosen on training out-of-fold predictions, not on test data.
- Association vs causation: scores prioritise outreach; they do not prove what causes subscription.
- Do NOT claim revenue/cost savings: no cost data exists in the dataset.
