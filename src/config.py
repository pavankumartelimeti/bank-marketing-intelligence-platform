"""Central configuration: paths, constants, database URL."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = ROOT / "data" / "raw" / "bank-full.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "bank_cleaned.csv"
CLEANING_REPORT = PROCESSED_DIR / "cleaning_report.json"

MODELS_DIR = ROOT / "models"
CANDIDATES_DIR = MODELS_DIR / "candidates"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SQL_DIR = ROOT / "sql"
SQL_REPORT_DIR = REPORTS_DIR / "sql"
LOGS_DIR = ROOT / "logs"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
EXPECTED_ROWS = 45211
EXPECTED_YES = 5289

RANDOM_STATE = 42
TEST_SIZE = 0.20

# MySQL connection (override with environment variables; never hard-code real passwords)
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "bank_marketing")
TABLE_NAME = "bank_customers"


def get_db_url(include_db: bool = True):
    """Build a SQLAlchemy URL (handles special characters in the password safely)."""
    from sqlalchemy.engine import URL  # lazy: the API/dashboard do not need SQLAlchemy
    return URL.create(
        "mysql+pymysql",
        username=DB_USER,
        password=DB_PASSWORD or None,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME if include_db else None,
    )
