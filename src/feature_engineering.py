"""Feature engineering + preprocessing pipelines.

IMPORTANT: `duration` is deliberately NOT a model feature. It is the length of the call, only known
AFTER the call happens, so using it would leak the outcome and make the model undeployable.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, TEST_SIZE

RAW_NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
FEATURES = RAW_NUMERIC + CATEGORICAL          # exactly what the API receives
TARGET = "subscribed"

# Numeric columns AFTER FeatureAdder
MODEL_NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous", "prev_contacted"]


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Create model features from raw customer fields.

    * prev_contacted : 1 if the client was contacted in a previous campaign (pdays != -1)
    * pdays          : -1 sentinel replaced by 0 (the flag above preserves the information)
    * balance        : signed log transform (handles negatives and heavy right skew)
    * campaign       : capped at 30 contacts, previous capped at 10 (extreme outliers)
    """

    def fit(self, X, y=None):
        missing = set(FEATURES) - set(X.columns)
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")
        return self

    def transform(self, X):
        missing = set(FEATURES) - set(X.columns)
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")
        X = X[FEATURES].copy()
        X["prev_contacted"] = (X["pdays"] != -1).astype(int)
        X["pdays"] = X["pdays"].where(X["pdays"] != -1, 0)
        X["balance"] = np.sign(X["balance"]) * np.log1p(np.abs(X["balance"]))
        X["campaign"] = X["campaign"].clip(upper=30)
        X["previous"] = X["previous"].clip(upper=10)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_NUMERIC + CATEGORICAL)


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """One-hot encode categoricals; standard-scale numerics only when the model needs it."""
    numeric_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric_step, MODEL_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def get_train_test(df: pd.DataFrame):
    """Stratified 80/20 split. Returns X_train, X_test, y_train, y_test (duration excluded)."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
