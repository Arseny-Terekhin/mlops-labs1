from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.schema import COLUMNS, validate_raw

PARAMS_PATH = Path("params.yaml")
TRAIN = Path("data/features/train.csv")
TEST = Path("data/features/test.csv")
POSITIVE_CLASS = ">50K"


def load_params(path: Path | str = PARAMS_PATH) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_params(params: dict[str, Any], path: Path | str = PARAMS_PATH) -> None:
    Path(path).write_text(
        yaml.safe_dump(params, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def download_raw(path: Path | str = PARAMS_PATH) -> Path:
    params = load_params(path)["data"]
    destination = Path(params["raw"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    try:
        urllib.request.urlretrieve(params["url"], destination)
    except Exception:
        archive = destination.with_suffix(".zip")
        urllib.request.urlretrieve(params["backup_url"], archive)
        with zipfile.ZipFile(archive) as zf:
            with zf.open("adult.data") as src, destination.open("wb") as dst:
                dst.write(src.read())
        archive.unlink(missing_ok=True)
    return destination


def read_raw(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        keep_default_na=False,
    )


def build(
    frame: pd.DataFrame,
    target: str,
    drop: list[str],
) -> pd.DataFrame:
    built = frame.drop(columns=[c for c in drop if c in frame.columns]).copy()
    non_numeric = [
        c for c in built.select_dtypes(exclude="number").columns if c != target
    ]
    for column in non_numeric:
        series = built[column].fillna("Unknown").astype(str).str.strip()
        built[column] = series.replace({"?": "Unknown", "": "Unknown"})
    numeric = [c for c in built.select_dtypes(include="number").columns if c != target]
    if numeric:
        built[numeric] = built[numeric].astype("float64")
    if target in built.columns:
        if not pd.api.types.is_numeric_dtype(built[target]):
            built[target] = (
                built[target].astype(str).str.strip() == POSITIVE_CLASS
            ).astype(int)
        ordered = [c for c in built.columns if c != target] + [target]
        built = built[ordered]
    return built


def split_data(
    frame: pd.DataFrame,
    target: str,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        frame,
        test_size=test_size,
        stratify=frame[target],
        random_state=seed,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def prepare(
    params_path: Path | str = PARAMS_PATH,
) -> tuple[tuple[int, int], tuple[int, int]]:
    params = load_params(params_path)
    data = params["data"]
    raw = read_raw(data["raw"])
    validated = validate_raw(raw)
    built = build(validated, target=data["target"], drop=list(data["drop"]))
    train, test = split_data(
        built,
        target=data["target"],
        test_size=float(data["test_size"]),
        seed=int(params["train"]["seed"]),
    )
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN, index=False)
    test.to_csv(TEST, index=False)
    print(f"prepare    схема пройдена: train={train.shape}, test={test.shape}")
    return train.shape, test.shape


def read_features(path: Path | str) -> tuple[pd.DataFrame, pd.Series]:
    target = load_params()["data"]["target"]
    frame = pd.read_csv(path, keep_default_na=False)
    numeric = [c for c in frame.select_dtypes(include="number").columns if c != target]
    if numeric:
        frame[numeric] = frame[numeric].astype("float64")
    return frame.drop(columns=[target]), frame[target]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "prepare"])
    args = parser.parse_args()
    if args.action == "download":
        path = download_raw()
        print(f"download   данные готовы: {path}")
    else:
        prepare()


if __name__ == "__main__":
    main()
