from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import build, split_data


def sample_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    size = 200
    return pd.DataFrame(
        {
            "age": rng.integers(18, 75, size),
            "workclass": rng.choice(["Private", "?", "State-gov"], size),
            "fnlwgt": rng.integers(10_000, 300_000, size),
            "education": "Bachelors",
            "education_num": rng.integers(1, 17, size),
            "marital_status": "Never-married",
            "occupation": rng.choice(["Adm-clerical", "?"], size),
            "relationship": "Not-in-family",
            "race": "White",
            "sex": rng.choice(["Male", "Female"], size),
            "capital_gain": rng.choice([0, 0, 5000], size),
            "capital_loss": 0,
            "hours_per_week": rng.integers(20, 60, size),
            "native_country": "United-States",
            "income": rng.choice(["<=50K", ">50K"], size, p=[0.75, 0.25]),
        }
    )


def test_dropped_columns_are_removed_and_target_is_last() -> None:
    built = build(sample_frame(), target="income", drop=["fnlwgt", "education"])
    assert "fnlwgt" not in built.columns
    assert "education" not in built.columns
    assert built.columns[-1] == "income"
    assert set(built["income"]) <= {0, 1}


def test_question_marks_are_replaced_with_unknown() -> None:
    built = build(sample_frame(), target="income", drop=["fnlwgt", "education"])
    assert "?" not in set(built["workclass"])
    assert "Unknown" in set(built["workclass"])
    assert "?" not in set(built["occupation"])


def test_numeric_features_are_cast_to_float() -> None:
    built = build(sample_frame(), target="income", drop=["fnlwgt", "education"])
    numeric_features = ["age", "education_num", "capital_gain", "hours_per_week"]
    for col in numeric_features:
        assert built[col].dtype == np.float64


def test_stratified_split_preserves_balance_and_reproducibility() -> None:
    built = build(sample_frame(), target="income", drop=["fnlwgt", "education"])
    train, test = split_data(built, target="income", test_size=0.2, seed=42)
    again, _ = split_data(built, target="income", test_size=0.2, seed=42)
    assert len(train) + len(test) == len(built)
    assert abs(train["income"].mean() - test["income"].mean()) < 0.03
    assert train.equals(again)
