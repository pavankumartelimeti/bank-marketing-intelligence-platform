import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BEST_MODEL_PATH, CLEAN_CSV, RAW_CSV  # noqa: E402

VALID_CUSTOMER = {
    "age": 35, "job": "management", "marital": "married", "education": "tertiary", "default": "no",
    "balance": 1500, "housing": "no", "loan": "no", "contact": "cellular", "day": 15, "month": "may",
    "campaign": 2, "pdays": -1, "previous": 0, "poutcome": "unknown",
}


@pytest.fixture(scope="session")
def valid_customer():
    return dict(VALID_CUSTOMER)


@pytest.fixture(scope="session")
def raw_df():
    if not RAW_CSV.exists():
        pytest.skip("Raw dataset missing: run `python -m src.download_data`")
    from src.data_cleaning import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def clean_df():
    if not CLEAN_CSV.exists():
        pytest.skip("Cleaned data missing: run `python run_pipeline.py`")
    return pd.read_csv(CLEAN_CSV)


@pytest.fixture(scope="session")
def model_path():
    if not BEST_MODEL_PATH.exists():
        pytest.skip("Model missing: run `python run_pipeline.py`")
    return BEST_MODEL_PATH
