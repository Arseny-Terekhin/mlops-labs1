from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.schema import validate_raw


def good_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [39, 50],
            "workclass": ["State-gov", "Private"],
            "fnlwgt": [77516, 83311],
            "education": ["Bachelors", "HS-grad"],
            "education_num": [13, 9],
            "marital_status": ["Never-married", "Married-civ-spouse"],
            "occupation": ["Adm-clerical", "Exec-managerial"],
            "relationship": ["Not-in-family", "Husband"],
            "race": ["White", "White"],
            "sex": ["Male", "Female"],
            "capital_gain": [2174, 0],
            "capital_loss": [0, 0],
            "hours_per_week": [40, 45],
            "native_country": ["United-States", "United-States"],
            "income": ["<=50K", ">50K"],
        }
    )


def test_valid_frame_passes() -> None:
    assert len(validate_raw(good_frame())) == 999


def test_age_out_of_range_is_rejected() -> None:
    frame = good_frame()
    frame.loc[0, "age"] = 150
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_hours_out_of_range_is_rejected() -> None:
    frame = good_frame()
    frame.loc[1, "hours_per_week"] = 200
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_invalid_target_is_rejected() -> None:
    frame = good_frame()
    frame.loc[0, "income"] = "100K"
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_lazy_validation_collects_all_errors() -> None:
    frame = good_frame()
    frame.loc[0, "age"] = -5
    frame.loc[1, "capital_gain"] = -10
    frame.loc[0, "sex"] = "Other"
    with pytest.raises(SchemaErrors) as exc_info:
        validate_raw(frame)
    failed_columns = set(exc_info.value.failure_cases["column"])
    assert {"age", "capital_gain", "sex"} <= failed_columns
