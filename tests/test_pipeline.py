import numpy as np
import pandas as pd
import pytest

from src.featurize import encode
from src.prepare import clean, split


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    size = 400
    return pd.DataFrame(
        {
            "age": rng.integers(17, 80, size),
            "workclass": rng.choice(["Private", "?", "State-gov"], size),
            "fnlwgt": rng.integers(10_000, 500_000, size),
            "education": "HS-grad",
            "education_num": rng.integers(1, 17, size),
            "sex": rng.choice(["Male", "Female"], size),
            "capital_gain": rng.choice([0, 0, 0, 5000], size),
            "capital_loss": 0,
            "income": rng.choice(["<=50K", ">50K"], size, p=[0.75, 0.25]),
        }
    )


def test_clean_binarizes_target_and_fills_unknown(frame):
    cleaned = clean(frame, "income")
    assert set(cleaned["income"]) <= {0, 1}
    assert "?" not in set(cleaned["workclass"])
    assert "Unknown" in set(cleaned["workclass"])


def test_random_split_is_stratified_and_reproducible(frame):
    cleaned = clean(frame, "income")
    train, test = split(cleaned, "income", 0.2, "random", seed=42)
    again, _ = split(cleaned, "income", 0.2, "random", seed=42)
    assert len(train) + len(test) == len(cleaned)
    assert abs(train["income"].mean() - test["income"].mean()) < 0.02
    assert train.equals(again)


def test_age_split_puts_older_people_in_test(frame):
    cleaned = clean(frame, "income")
    train, test = split(cleaned, "income", 0.2, "by_age", seed=42)
    assert train["age"].max() <= test["age"].min()


def test_encode_aligns_columns_and_keeps_target_last(frame):
    cleaned = clean(frame, "income")
    train, test = split(cleaned, "income", 0.2, "random", seed=42)
    train_x, test_x = encode(
        train,
        test,
        target="income",
        drop=["fnlwgt", "education"],
        log_capital=True,
    )
    assert list(train_x.columns) == list(test_x.columns)
    assert train_x.columns[-1] == "income"
    assert "fnlwgt" not in train_x.columns
    assert "workclass_Unknown" in train_x.columns
    assert train_x.select_dtypes(exclude="number").empty
