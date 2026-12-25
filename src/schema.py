from __future__ import annotations

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

WORKCLASSES = [
    "?",
    "Private",
    "Self-emp-not-inc",
    "Self-emp-inc",
    "Federal-gov",
    "Local-gov",
    "State-gov",
    "Without-pay",
    "Never-worked",
]

MARITAL_STATUSES = [
    "Married-civ-spouse",
    "Divorced",
    "Never-married",
    "Separated",
    "Widowed",
    "Married-spouse-absent",
    "Married-AF-spouse",
]

RELATIONSHIPS = [
    "Wife",
    "Own-child",
    "Husband",
    "Not-in-family",
    "Other-relative",
    "Unmarried",
]

RACES = [
    "White",
    "Asian-Pac-Islander",
    "Amer-Indian-Eskimo",
    "Other",
    "Black",
]

SEXES = ["Female", "Male"]

INCOME_CLASSES = ["<=50K", ">50K"]

RAW_SCHEMA = DataFrameSchema(
    {
        "age": Column(int, Check.in_range(0, 120), nullable=False),
        "workclass": Column(str, Check.isin(WORKCLASSES), nullable=False),
        "fnlwgt": Column(int, Check.greater_than_or_equal_to(0), nullable=False),
        "education": Column(str, Check.str_length(min_value=1), nullable=False),
        "education_num": Column(int, Check.in_range(1, 16), nullable=False),
        "marital_status": Column(str, Check.isin(MARITAL_STATUSES), nullable=False),
        "occupation": Column(str, Check.str_length(min_value=1), nullable=False),
        "relationship": Column(str, Check.isin(RELATIONSHIPS), nullable=False),
        "race": Column(str, Check.isin(RACES), nullable=False),
        "sex": Column(str, Check.isin(SEXES), nullable=False),
        "capital_gain": Column(int, Check.greater_than_or_equal_to(0), nullable=False),
        "capital_loss": Column(int, Check.greater_than_or_equal_to(0), nullable=False),
        "hours_per_week": Column(int, Check.in_range(1, 168), nullable=False),
        "native_country": Column(str, Check.str_length(min_value=1), nullable=False),
        "income": Column(str, Check.isin(INCOME_CLASSES), nullable=False),
    },
    strict=False,
    coerce=True,
    name="raw_adult",
)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    return RAW_SCHEMA.validate(frame, lazy=True)
