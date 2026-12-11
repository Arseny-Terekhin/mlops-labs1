from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ensure_parent, get_logger, load_params

log = get_logger("featurize")

IN = {
    "train": Path("data/processed/train.csv"),
    "test": Path("data/processed/test.csv"),
}
OUT = {
    "train": Path("data/features/train.csv"),
    "test": Path("data/features/test.csv"),
}
CAPITAL_COLUMNS = ("capital_gain", "capital_loss")


def encode(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    drop: list[str],
    log_capital: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_x = train.drop(columns=[c for c in drop if c in train.columns])
    test_x = test.drop(columns=[c for c in drop if c in test.columns])

    if log_capital:
        for column in CAPITAL_COLUMNS:
            train_x[column] = np.log1p(train_x[column])
            test_x[column] = np.log1p(test_x[column])

    categorical = [
        c
        for c in train_x.columns
        if c != target and not pd.api.types.is_numeric_dtype(train_x[c])
    ]
    train_enc = pd.get_dummies(train_x, columns=categorical, dtype=int)
    test_enc = pd.get_dummies(test_x, columns=categorical, dtype=int)
    test_enc = test_enc.reindex(columns=train_enc.columns, fill_value=0)

    ordered = [c for c in train_enc.columns if c != target] + [target]
    return train_enc[ordered], test_enc[ordered]


def main() -> None:
    params = load_params()
    target = params["data"]["target"]
    drop = list(params["data"]["drop"])
    log_capital = bool(params["featurize"]["log_capital"])

    train = pd.read_csv(IN["train"], keep_default_na=False)
    test = pd.read_csv(IN["test"], keep_default_na=False)
    built = dict(
        zip(
            ("train", "test"),
            encode(train, test, target, drop, log_capital),
            strict=True,
        )
    )

    for part, frame in built.items():
        frame.to_csv(ensure_parent(OUT[part]), index=False)
        log.info("%s: %d строк, признаков %d", part, len(frame), frame.shape[1] - 1)


if __name__ == "__main__":
    main()
