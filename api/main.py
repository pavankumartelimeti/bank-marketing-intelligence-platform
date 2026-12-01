"""FastAPI backend: loads the saved model once and serves predictions.

Run (from project root):  uvicorn api.main:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs
"""
import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # lets `import src...` work (the saved pipeline references src.feature_engineering)
    sys.path.insert(0, str(ROOT))

from api.schemas import CustomerInput, HealthResponse, PredictionResponse  # noqa: E402
from src.config import BEST_MODEL_PATH, LOGS_DIR, METADATA_PATH  # noqa: E402
from src.feature_engineering import FEATURES  # noqa: E402

LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOGS_DIR / "api.log", encoding="utf-8")],
)
logger = logging.getLogger("bank_api")

state: dict = {"model": None, "meta": None}


def load_artifacts() -> None:
    try:
        state["model"] = joblib.load(BEST_MODEL_PATH)
        state["meta"] = json.loads(METADATA_PATH.read_text())
        logger.info("Loaded model '%s' (threshold=%s)", state["meta"]["model_name"], state["meta"]["decision_threshold"])
    except Exception:  # noqa: BLE001
        state["model"], state["meta"] = None, None
        logger.exception("Could not load model artifacts. Run `python run_pipeline.py` first.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Bank Marketing Prediction API",
    description="Predicts the probability that a customer subscribes to a term deposit. "
                "Trained on the UCI Bank Marketing dataset; `duration` is excluded to avoid data leakage.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body", "message": e["msg"],
               "type": e["type"]} for e in exc.errors()]
    logger.warning("Validation error on %s: %s", request.url.path, [e["field"] for e in errors])
    return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": errors})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def tier_and_recommendation(prob: float, threshold: float, base_rate: float) -> tuple[str, str]:
    if prob >= threshold:
        return "High", "High priority: include in the next call list and assign an experienced agent."
    if prob >= base_rate:
        return "Medium", "Medium priority: contact if capacity allows, preferably via a low-cost channel."
    return "Low", "Low priority: deprioritise or use low-cost outreach (email/SMS) instead of a phone call."


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    loaded = state["model"] is not None
    body = HealthResponse(status="healthy" if loaded else "unhealthy", model_loaded=loaded,
                          model_name=state["meta"]["model_name"] if loaded else None)
    return JSONResponse(status_code=200 if loaded else 503, content=body.model_dump())


@app.get("/model-info", tags=["system"])
def model_info():
    if state["meta"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    m = state["meta"]
    return {k: m.get(k) for k in ("model_name", "decision_threshold", "base_rate_train", "features",
                                  "excluded_features", "trained_at_utc", "test_metrics")}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(customer: CustomerInput):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    meta = state["meta"]
    try:
        frame = pd.DataFrame([customer.model_dump()])[FEATURES]
        prob = float(state["model"].predict_proba(frame)[0, 1])
    except Exception:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")
    threshold = float(meta["decision_threshold"])
    tier, rec = tier_and_recommendation(prob, threshold, float(meta["base_rate_train"]))
    label = int(prob >= threshold)
    logger.info("Prediction: prob=%.4f label=%d tier=%s", prob, label, tier)
    return PredictionResponse(
        prediction=label, prediction_label="yes" if label else "no",
        subscription_probability=round(prob, 4), decision_threshold=threshold,
        priority_tier=tier, recommendation=rec, model_name=meta["model_name"],
    )
