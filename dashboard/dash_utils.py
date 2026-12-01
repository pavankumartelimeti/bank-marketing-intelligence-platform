"""Shared helpers for the Streamlit dashboard. The dashboard never loads the ML model:
predictions come from the FastAPI service over HTTP."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def _api_url() -> str:
    """API base URL: env var, then Streamlit secrets, then local default."""
    if os.getenv("BANK_API_URL"):
        return os.environ["BANK_API_URL"].rstrip("/")
    try:
        return str(st.secrets["BANK_API_URL"]).rstrip("/")
    except Exception:  # noqa: BLE001 - no secrets configured
        return "http://127.0.0.1:8000"


API_URL = _api_url()
CLEAN_CSV = ROOT / "data" / "processed" / "bank_cleaned.csv"
REPORTS = ROOT / "reports"
AGE_ORDER = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
BAL_ORDER = ["Negative", "0-500", "500-2k", "2k-5k", "5k+"]
MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def setup(title: str):
    st.set_page_config(page_title=f"{title} | Bank Marketing", page_icon="🏦", layout="wide")
    st.title(title)
    with st.sidebar:
        st.caption("Bank Marketing Intelligence Platform")
        st.caption("Data: UCI Bank Marketing (45,211 contacts)")


@st.cache_data
def load_data() -> pd.DataFrame:
    if not CLEAN_CSV.exists():
        st.error("Cleaned data not found. Run `python run_pipeline.py` first.")
        st.stop()
    return pd.read_csv(CLEAN_CSV)


@st.cache_data
def load_json(name: str):
    path = REPORTS / name
    if not path.exists():
        st.error(f"{name} not found. Run `python run_pipeline.py` first.")
        st.stop()
    return json.loads(path.read_text())


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    path = REPORTS / name
    if not path.exists():
        st.error(f"{name} not found. Run `python run_pipeline.py` first.")
        st.stop()
    return pd.read_csv(path)


def rate_by(df: pd.DataFrame, col: str, order=None) -> pd.DataFrame:
    g = df.groupby(col).agg(customers=("subscribed", "size"), subscriptions=("subscribed", "sum"),
                            rate=("subscribed", "mean")).reset_index()
    g["rate"] = (g["rate"] * 100).round(2)
    if order:
        g[col] = pd.Categorical(g[col], order, ordered=True)
        g = g.sort_values(col)
    else:
        g = g.sort_values("rate", ascending=False)
    return g


def api_health() -> tuple[bool, str]:
    try:
        r = requests.get(f"{API_URL}/health", timeout=45)  # free hosts sleep; first call can be slow
        return r.status_code == 200, r.json().get("model_name", "")
    except requests.RequestException:
        return False, ""
