import json

import joblib
import pandas as pd

from src.config import METADATA_PATH
from src.feature_engineering import FEATURES


def test_model_loads_and_predicts_probabilities(model_path, clean_df):
    model = joblib.load(model_path)
    proba = model.predict_proba(clean_df[FEATURES].head(100))
    assert proba.shape == (100, 2)
    assert ((proba >= 0) & (proba <= 1)).all() and abs(proba.sum(axis=1) - 1).max() < 1e-9


def test_prediction_for_single_customer(model_path, valid_customer):
    model = joblib.load(model_path)
    p = model.predict_proba(pd.DataFrame([valid_customer])[FEATURES])[0, 1]
    assert 0.0 <= p <= 1.0


def test_metadata_documents_leakage_exclusion(model_path):
    meta = json.loads(METADATA_PATH.read_text())
    assert "duration" in meta["excluded_features"] and "duration" not in meta["features"]
    assert 0 < meta["decision_threshold"] < 1
    assert meta["test_metrics"]["roc_auc"] > 0.5
