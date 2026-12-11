from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import validate_raw
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("prepare")

TRAIN_OUT = Path("data/processed/train.csv")
TEST_OUT = Path("data/processed/test.csv")
POSITIVE_CLASS = ">50K"


def check(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    validated = validate_raw(frame)
    log.info("схема пройдена: %d строк, %d колонок", len(validated), validated.shape[1])
    if validated[target].isna().any():
        raise ValueError(f"в целевой переменной {target} есть пропуски")
    return validated


def clean(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in cleaned.columns:
        if not pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].str.strip().replace("?", "Unknown")
    cleaned[target] = (cleaned[target] == POSITIVE_CLASS).astype(int)
    return cleaned.drop_duplicates().reset_index(drop=True)


def split(
    frame: pd.DataFrame, target: str, test_size: float, strategy: str, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "by_age":
        ordered = frame.sort_values("age", kind="stable").reset_index(drop=True)
        edge = int(len(ordered) * (1 - test_size))
        return ordered.iloc[:edge], ordered.iloc[edge:]
    if strategy == "random":
        train, test = train_test_split(
            frame, test_size=test_size, random_state=seed, stratify=frame[target]
        )
        return train.reset_index(drop=True), test.reset_index(drop=True)
    raise ValueError(f"неизвестная стратегия разбиения: {strategy}")


def main() -> None:
    params = load_params()
    data_params = params["data"]
    target = data_params["target"]

    raw = pd.read_csv(data_params["raw"], keep_default_na=False)
    raw = check(raw, target)
    cleaned = clean(raw, target)

    train, test = split(
        cleaned,
        target=target,
        test_size=float(data_params["test_size"]),
        strategy=str(data_params["split"]),
        seed=int(params["train"]["seed"]),
    )

    train.to_csv(ensure_parent(TRAIN_OUT), index=False)
    test.to_csv(ensure_parent(TEST_OUT), index=False)
    log.info(
        "обучение: %d строк (возраст %d—%d, доля >50K %.3f), "
        "тест: %d строк (возраст %d—%d, доля >50K %.3f)",
        len(train),
        train["age"].min(),
        train["age"].max(),
        train[target].mean(),
        len(test),
        test["age"].min(),
        test["age"].max(),
        test[target].mean(),
    )


if __name__ == "__main__":
    main()
