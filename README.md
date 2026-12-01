# Bank Marketing Intelligence & Customer Conversion Platform

End-to-end data science project on the **real UCI Bank Marketing dataset** (45,211 phone-campaign contacts of a Portuguese bank). It predicts which customers are likely to subscribe to a term deposit so campaigns can prioritise who to call.

**Stack:** Python, Pandas, NumPy, MySQL, SQLAlchemy, PyMySQL, Scikit-learn, FastAPI, Pydantic, Uvicorn, Streamlit, Plotly, Matplotlib, Seaborn, Pytest, Postman/Newman, Joblib, Git.

![Architecture](docs/architecture.png)

## Business problem
Calling every customer is expensive: only **11.70%** (5,289 / 45,211) subscribe. The goal is to (1) analyse who converts, (2) score customers by subscription probability *before* the call, and (3) expose the score through an API and dashboard.

> **Data leakage control:** `duration` (call length) is excluded from all models because it is only known after the call.

## Results (measured on a held-out 20% stratified test set, n = 9,043)
Model selection used **5-fold cross-validated ROC-AUC on the training set only**. The decision threshold was tuned on out-of-fold training predictions (max F1), never on test data.

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.767 | 0.772 | 0.464 | 0.438 | 0.451 | 0.875 | 0.65 |
| Decision Tree | 0.773 | 0.778 | 0.470 | 0.503 | 0.486 | 0.876 | 0.73 |
| **Random Forest (selected)** | **0.795** | **0.803** | 0.446 | 0.548 | 0.492 | 0.867 | 0.19 |

* Always predicting "no" gives 88.3% accuracy and finds no subscribers, so accuracy alone is not used to choose a model.
* **Targeting value:** contacting the top 20% of customers ranked by the Random Forest reaches **61.6%** of all subscribers (random targeting: 20%). Top-decile lift: **4.34x**.
* Random Forest confusion matrix at threshold 0.19: TN 7,264 / FP 721 / FN 478 / TP 580.
* Class imbalance: `class_weight` was a tuned hyperparameter; cross-validation kept it for Logistic Regression and Decision Tree but not for Random Forest.
* Top predictors (permutation importance): `month`, `contact`, `pdays`, `poutcome`, `day`, `housing`. These are **associations, not causes** (see `reports/model_interpretation.md`).

## Key business insights (from MySQL queries, `reports/sql_insights.md`)
* Previous campaign success converts at 64.7% vs 9.2% with no history.
* Students (28.7%) and retirees (22.8%) convert most; blue-collar least (7.3%).
* 1 contact in a campaign: 14.6% vs 11+ contacts: 3.9% (diminishing returns).
* May holds ~30% of all contacts but converts at only 6.7%.
* `contact = unknown` (28.8% of records) converts at 4.1% vs 14.9% for cellular.

## Project structure
```
data/raw/bank-full.csv      real UCI data          data/processed/   cleaned data + cleaning report
src/                        config, download_data, data_cleaning, feature_engineering,
                            sql_analysis, train_model, evaluate_model
sql/queries.sql             11 business queries    notebooks/01_eda.ipynb   executed EDA
api/                        FastAPI (main.py, schemas.py)
dashboard/                  Streamlit: app.py + pages/ (4 pages)
models/                     best_model.joblib, preprocessor.joblib, model_metadata.json
reports/                    metrics, ROC, lift, importance, SQL results, figures
postman/                    Postman collection    tests/   27 pytest tests
run_pipeline.py             one command to rebuild everything
```

## Setup (Windows PowerShell)
```powershell
cd bank-marketing-intelligence-platform
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

### 1. Run the pipeline
```powershell
$env:DB_USER="root"; $env:DB_PASSWORD="your_mysql_password"   # MySQL must be running
python run_pipeline.py                  # add --skip-sql if you have no MySQL yet
```
Takes a few minutes (Random Forest grid search). Re-running gives identical results (fixed seeds).

### 2. Start the API (terminal 1) and dashboard (terminal 2)
```powershell
python -m uvicorn api.main:app --port 8000        # Swagger docs: http://127.0.0.1:8000/docs
streamlit run dashboard/app.py                    # http://localhost:8501
```

### 3. Tests
```powershell
python -m pytest -q                                # 27 tests (API tests need the trained model)
npm install -g newman; newman run postman/bank_marketing_api.postman_collection.json
```
Or import the collection into Postman and set `base_url` = `http://127.0.0.1:8000`.

## API
`GET /health` | `GET /model-info` | `POST /predict`
```json
{"age":35,"job":"management","marital":"married","education":"tertiary","default":"no","balance":1500,
 "housing":"no","loan":"no","contact":"cellular","day":15,"month":"mar","campaign":2,"pdays":-1,"previous":0,"poutcome":"unknown"}
```
Returns `prediction`, `prediction_label`, `subscription_probability`, `decision_threshold`, `priority_tier`, `recommendation`. Invalid input returns HTTP 422 with per-field errors; `duration` is rejected on purpose; `pdays = -1` must match `previous = 0` (true for 100% of the real data).

## Design decisions
* `unknown` categories are kept (informative; 82% of `poutcome`, 29% of `contact`). `pdays = -1` becomes a `prev_contacted` flag.
* All preprocessing lives inside one sklearn `Pipeline` so training and API use identical transformations.
* The dashboard calls the API over HTTP and never loads the model.

## Limitations
* One bank, 2008-2010 data; patterns may not transfer to other banks or today.
* Rows are contact records; the dataset has no customer ID (`customer_id` is a row number).
* Rates and importances are associations; validate any strategy change with an A/B test.
* No cost/revenue data, so no profit claims are made.
* Grid-search optima for tree depth landed on the edge of the grid; a wider search could add small gains.

## Deployment
See **DEPLOY.md** for free hosting (Render for the API, Streamlit Community Cloud for the dashboard).

## Screenshots
![Executive Overview](reports/screenshots/1_executive_overview.png)
![Overview charts](reports/screenshots/1b_overview_charts.png)
![Customer Analytics](reports/screenshots/2_customer_analytics_a.png)
![Customer Analytics - segments](reports/screenshots/2_customer_analytics_b.png)
![Model Performance](reports/screenshots/3_model_performance.png)

## Data & license
Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0).

