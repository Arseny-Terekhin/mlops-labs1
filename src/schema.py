from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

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

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "age": pa.Column("int64", pa.Check.in_range(0, 120)),
        "workclass": pa.Column(
            checks=pa.Check.isin(
                [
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
            )
        ),
        "fnlwgt": pa.Column("int64", pa.Check.ge(0)),
        "education": pa.Column(),
        "education_num": pa.Column("int64", pa.Check.in_range(1, 16)),
        "marital_status": pa.Column(
            checks=pa.Check.isin(
                [
                    "Married-civ-spouse",
                    "Divorced",
                    "Never-married",
                    "Separated",
                    "Widowed",
                    "Married-spouse-absent",
                    "Married-AF-spouse",
                ]
            )
        ),
        "occupation": pa.Column(),
        "relationship": pa.Column(
            checks=pa.Check.isin(
                [
                    "Wife",
                    "Own-child",
                    "Husband",
                    "Not-in-family",
                    "Other-relative",
                    "Unmarried",
                ]
            )
        ),
        "race": pa.Column(
            checks=pa.Check.isin(
                [
                    "White",
                    "Asian-Pac-Islander",
                    "Amer-Indian-Eskimo",
                    "Other",
                    "Black",
                ]
            )
        ),
        "sex": pa.Column(checks=pa.Check.isin(["Female", "Male"])),
        "capital_gain": pa.Column("int64", pa.Check.ge(0)),
        "capital_loss": pa.Column("int64", pa.Check.ge(0)),
        "hours_per_week": pa.Column("int64", pa.Check.in_range(1, 168)),
        "native_country": pa.Column(),
        "income": pa.Column(checks=pa.Check.isin(["<=50K", ">50K"])),
    },
    strict=True,
    coerce=True,
)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    return RAW_SCHEMA.validate(frame)
