import numpy as np
import pytest

from src.feature_engineering import (FEATURES, FeatureAdder, build_preprocessor, get_train_test, MODEL_NUMERIC)


def test_duration_is_not_a_model_feature():
    assert "duration" not in FEATURES


def test_feature_adder_transforms_values(clean_df):
    out = FeatureAdder().fit_transform(clean_df[FEATURES].head(500))
    assert "prev_contacted" in out.columns and out["pdays"].min() >= 0
    assert out["campaign"].max() <= 30 and out["previous"].max() <= 10
    row = clean_df[FEATURES].head(1).copy()
    row["balance"] = -100
    assert FeatureAdder().transform(row)["balance"].iloc[0] == pytest.approx(-np.log1p(100))


def test_feature_adder_requires_columns(clean_df):
    with pytest.raises(ValueError):
        FeatureAdder().transform(clean_df[FEATURES].drop(columns=["age"]))


def test_preprocessor_output_shape_and_no_nans(clean_df):
    X = FeatureAdder().fit_transform(clean_df[FEATURES].head(1000))
    Z = build_preprocessor(scale=True).fit_transform(X)
    assert Z.shape[0] == 1000 and Z.shape[1] > len(MODEL_NUMERIC) and not np.isnan(Z).any()


def test_unseen_category_does_not_crash(clean_df):
    X = FeatureAdder().fit_transform(clean_df[FEATURES].head(500))
    pre = build_preprocessor().fit(X)
    new = X.head(1).copy()
    new["job"] = "astronaut"
    assert pre.transform(new).shape[0] == 1


def test_split_is_stratified(clean_df):
    _, _, y_tr, y_te = get_train_test(clean_df)
    assert abs(y_tr.mean() - y_te.mean()) < 0.002
    assert len(y_tr) + len(y_te) == len(clean_df)
