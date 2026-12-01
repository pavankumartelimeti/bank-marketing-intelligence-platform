"""Data loading, validation and cleaning for the UCI Bank Marketing dataset.

Usage:  python -m src.data_cleaning
Outputs: data/processed/bank_cleaned.csv and data/processed/cleaning_report.json
"""
import json

import numpy as np
import pandas as pd

from src.config import CLEAN_CSV, CLEANING_REPORT, PROCESSED_DIR, RAW_CSV

EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y",
]
CATEGORICAL_COLUMNS = [
    "job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome", "y",
]
NUMERIC_COLUMNS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

AGE_BINS = [0, 24, 34, 44, 54, 64, 120]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
BALANCE_BINS = [-np.inf, 0, 500, 2000, 5000, np.inf]
BALANCE_LABELS = ["Negative", "0-500", "500-2k", "2k-5k", "5k+"]


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw semicolon-separated file."""
    return pd.read_csv(path, sep=";")


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if columns or basic value ranges are wrong."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric, found {df[col].dtype}")
    checks = {
        "age must be 18-100": df["age"].between(18, 100).all(),
        "day must be 1-31": df["day"].between(1, 31).all(),
        "duration must be >= 0": (df["duration"] >= 0).all(),
        "campaign must be >= 1": (df["campaign"] >= 1).all(),
        "pdays must be >= -1": (df["pdays"] >= -1).all(),
        "previous must be >= 0": (df["previous"] >= 0).all(),
        "month must be a valid month": df["month"].isin(MONTHS).all(),
        "y must be yes/no": df["y"].isin(["yes", "no"]).all(),
    }
    failed = [msg for msg, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Validation failed: {failed}")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw frame and return (clean_df, report).

    Decisions (documented in README):
    * No nulls exist, but 'unknown' is a placeholder for missing info. It is KEPT as its own
      category because it is informative (e.g. contact='unknown') and not safely imputable.
    * Exact duplicate rows are dropped (none expected).
    * pdays == -1 means 'not previously contacted' (sentinel, not a real number of days).
    * Analysis-only columns (age_group, balance_segment, ...) are added for EDA/SQL.
      The ML pipeline builds its own features from the raw columns.
    """
    report: dict = {"rows_raw": int(len(df)), "columns_raw": int(df.shape[1])}

    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype).startswith("str"):
            out[col] = out[col].astype(str).str.strip().str.lower()

    report["null_counts"] = {c: int(v) for c, v in out.isna().sum().items()}
    report["total_nulls"] = int(out.isna().sum().sum())
    report["unknown_counts"] = {
        c: int((out[c] == "unknown").sum()) for c in CATEGORICAL_COLUMNS if (out[c] == "unknown").any()
    }
    report["unknown_pct"] = {c: round(100 * v / len(out), 2) for c, v in report["unknown_counts"].items()}

    dups = int(out.duplicated().sum())
    report["duplicate_rows"] = dups
    out = out.drop_duplicates().reset_index(drop=True)

    validate_schema(out)

    # Outlier profile (kept, not removed: large balances/campaign counts are real customers)
    report["outliers_iqr"] = {}
    for col in ["age", "balance", "campaign", "previous", "duration"]:
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((out[col] < q1 - 1.5 * iqr) | (out[col] > q3 + 1.5 * iqr)).sum())
        report["outliers_iqr"][col] = {"count": n, "pct": round(100 * n / len(out), 2)}

    # Target + analysis helpers
    out.insert(0, "customer_id", np.arange(1, len(out) + 1))  # row id; dataset has no customer key
    out["subscribed"] = (out["y"] == "yes").astype(int)
    out["age_group"] = pd.cut(out["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    out["balance_segment"] = pd.cut(out["balance"], bins=BALANCE_BINS, labels=BALANCE_LABELS).astype(str)
    out["previously_contacted"] = (out["pdays"] != -1).astype(int)

    report["rows_clean"] = int(len(out))
    report["subscription_rate_pct"] = round(100 * out["subscribed"].mean(), 2)
    report["class_counts"] = {k: int(v) for k, v in out["y"].value_counts().items()}
    report["pdays_minus1_equals_previous0"] = bool(((out["pdays"] == -1) == (out["previous"] == 0)).all())
    return out, report


def run() -> pd.DataFrame:
    raw = load_raw()
    clean_df, report = clean(raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_CSV, index=False)
    CLEANING_REPORT.write_text(json.dumps(report, indent=2))
    print(f"[clean] {report['rows_raw']} raw rows -> {report['rows_clean']} clean rows "
          f"({report['duplicate_rows']} duplicates, {report['total_nulls']} nulls)")
    print(f"[clean] subscription rate: {report['subscription_rate_pct']}%")
    print(f"[clean] saved {CLEAN_CSV}")
    return clean_df


if __name__ == "__main__":
    run()
