import pandas as pd
import pytest

from src.data_cleaning import clean, validate_schema


def test_raw_dataset_is_the_real_uci_file(raw_df):
    assert raw_df.shape == (45211, 17)
    assert (raw_df["y"] == "yes").sum() == 5289


def test_clean_adds_target_and_keeps_rows(raw_df):
    out, report = clean(raw_df)
    assert len(out) == 45211 and report["duplicate_rows"] == 0
    assert set(out["subscribed"].unique()) == {0, 1}
    assert abs(out["subscribed"].mean() - 5289 / 45211) < 1e-9
    assert {"age_group", "balance_segment", "customer_id"} <= set(out.columns)


def test_clean_removes_duplicates_and_normalises_text(raw_df):
    sample = raw_df.head(50).copy()
    sample.loc[0, "job"] = "  MANAGEMENT "
    dup = pd.concat([sample, sample.iloc[[3]]], ignore_index=True)
    out, report = clean(dup)
    assert report["duplicate_rows"] == 1 and len(out) == 50
    assert out.loc[0, "job"] == "management"


def test_validation_rejects_bad_values(raw_df):
    bad = raw_df.head(20).copy()
    bad.loc[0, "age"] = 5
    with pytest.raises(ValueError):
        validate_schema(bad)
    with pytest.raises(ValueError):
        validate_schema(raw_df.head(20).drop(columns=["balance"]))
