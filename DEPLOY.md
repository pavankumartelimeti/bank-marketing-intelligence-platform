# Deployment Guide (free tier, no Docker)

Architecture online: **GitHub** (code) -> **Render** (FastAPI) <- HTTP <- **Streamlit Community Cloud** (dashboard).
Order matters: deploy the API first, because the dashboard needs its URL.

## Step 0 - Before you push (important)
1. Run `python run_pipeline.py` on your PC so `models/best_model.joblib` is trained with YOUR scikit-learn version.
2. Check your version: `pip show scikit-learn`. In `requirements-api.txt` set `scikit-learn==<your version>`
   (a model must be loaded with the same scikit-learn version that saved it).
3. Run `python -m pytest -q` - everything must pass.
4. Do NOT commit passwords. The repo contains none (MySQL credentials come from environment variables).

## Step 1 - Push to GitHub (PowerShell)
Create an empty repo on github.com named `bank-marketing-intelligence-platform` (no README), then:
```powershell
cd bank-marketing-intelligence-platform
git init
git add .
git commit -m "Bank Marketing Intelligence & Customer Conversion Platform"
git branch -M main
git remote add origin https://github.com/<your-username>/bank-marketing-intelligence-platform.git
git push -u origin main
```
Required files in the repo (already in the zip): `models/best_model.joblib`, `models/model_metadata.json`,
`data/processed/bank_cleaned.csv`, `reports/`, `requirements-api.txt`, `dashboard/requirements.txt`, `render.yaml`.

## Step 2 - Deploy the API on Render
1. Sign in at https://render.com with GitHub -> **New +** -> **Web Service** -> pick your repo.
2. Settings (or use the included `render.yaml` Blueprint):
   - Runtime: **Python 3**; Instance type: **Free**
   - Build command: `pip install -r requirements-api.txt`
   - Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
   - Env var: `PYTHON_VERSION` = `3.12.3`
   - Health check path: `/health`
3. Deploy. You get a URL like `https://bank-marketing-api-xxxx.onrender.com`.
4. Verify:
```powershell
curl https://bank-marketing-api-xxxx.onrender.com/health
```
   Swagger docs: `https://bank-marketing-api-xxxx.onrender.com/docs`
5. Re-run Postman/Newman against it by changing `base_url`:
```powershell
newman run postman/bank_marketing_api.postman_collection.json --env-var "base_url=https://bank-marketing-api-xxxx.onrender.com"
```
Note: the free plan sleeps after ~15 min idle; the first request after that can take 30-60 seconds.

## Step 3 - Deploy the dashboard on Streamlit Community Cloud
1. Go to https://share.streamlit.io -> sign in with GitHub -> **Create app**.
2. Repository: your repo, Branch: `main`, **Main file path: `dashboard/app.py`**.
3. **Advanced settings** -> Python 3.12 -> **Secrets**, paste (use YOUR Render URL, no trailing slash):
```toml
BANK_API_URL = "https://bank-marketing-api-xxxx.onrender.com"
```
4. Deploy. Open the **Customer Prediction** page: the sidebar should show "API online".
   If the API was asleep, wait a minute and refresh.

## Step 4 - After deploying
- Add both live links and screenshots to `README.md`.
- Put the GitHub link (and live dashboard link) on your resume.
- Test an invalid input on the live site (e.g. age 5 through Swagger) to confirm 422 errors work.

## Troubleshooting
| Problem | Fix |
|---|---|
| Render: `ModuleNotFoundError: src` | Start command must run from the repo root: `uvicorn api.main:app ...` |
| API: "Model not loaded" | `models/best_model.joblib` was not committed (check `.gitignore`/`git status`) |
| Version / unpickle error | scikit-learn version in `requirements-api.txt` differs from the one used to train |
| Dashboard: "API not reachable" | Wrong/missing `BANK_API_URL` secret, or API asleep (wait, refresh) |
| Dashboard: file not found | `data/processed/bank_cleaned.csv` and `reports/` must be committed |
| Streamlit page order wrong | Page order comes from filenames in `dashboard/pages/` |

## Production caveats (be honest in interviews)
This is a portfolio deployment: no authentication, no rate limiting, free-tier cold starts, and the dashboard's data
is a static snapshot. Real systems add auth, monitoring and model retraining.
