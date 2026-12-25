from __future__ import annotations

import pandas as pd

from src.predict import prepare_features

PARAMS = {
    "data": {"target": "income", "drop": ["fnlwgt", "education"]},
}

FEATURES = [
    "age",
    "workclass",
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
]


def raw_batch() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sex": ["Male", "Female"],
            "age": [35, 42],
            "fnlwgt": [120000, 95000],
            "education": ["Bachelors", "Masters"],
            "workclass": ["?", "Private"],
            "education_num": [13, 14],
            "marital_status": ["Never-married", "Married-civ-spouse"],
            "occupation": ["Adm-clerical", "Exec-managerial"],
            "relationship": ["Not-in-family", "Wife"],
            "race": ["White", "White"],
            "capital_gain": [0, 7298],
            "capital_loss": [0, 0],
            "hours_per_week": [40, 45],
            "native_country": ["United-States", "United-States"],
            "income": ["<=50K", ">50K"],
        }
    )


def test_columns_match_model_order() -> None:
    prepared = prepare_features(raw_batch(), PARAMS, FEATURES)
    assert list(prepared.columns) == FEATURES
    assert "income" not in prepared.columns


def test_missing_feature_becomes_empty_column() -> None:
    prepared = prepare_features(raw_batch(), PARAMS, [*FEATURES, "extra_feature"])
    assert prepared["extra_feature"].isna().all()


def test_question_mark_in_batch_is_cleaned() -> None:
    prepared = prepare_features(raw_batch(), PARAMS, FEATURES)
    assert prepared.loc[0, "workclass"] == "Unknown"
