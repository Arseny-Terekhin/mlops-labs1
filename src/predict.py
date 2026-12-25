from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data import build, load_params
from src.schema import COLUMNS

MODEL_FILE = Path("models/model.joblib")


def load_local(path: Path = MODEL_FILE) -> tuple[Any, list[str]]:
    bundle = joblib.load(path)
    return bundle["model"], list(bundle["features"])


def load_from_registry(model_name: str, alias: str) -> tuple[Any, list[str]]:
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    return model, list(model.feature_names_in_)


def prepare_features(
    frame: pd.DataFrame,
    params: dict[str, Any],
    features: list[str],
) -> pd.DataFrame:
    target = params["data"]["target"]
    built = build(frame, target=target, drop=list(params["data"]["drop"]))
    return built.reindex(columns=features)


def read_input_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    if "age" not in frame.columns and frame.shape[1] == len(COLUMNS):
        return pd.read_csv(
            path,
            header=None,
            names=COLUMNS,
            skipinitialspace=True,
            keep_default_na=False,
        )
    return frame


def main() -> None:
    params = load_params()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", default=None)
    args = parser.parse_args()

    if args.from_registry:
        model, features = load_from_registry(
            params["mlflow"]["model_name"],
            args.from_registry,
        )
        source = f"реестр, алиас {args.from_registry}"
    else:
        model, features = load_local()
        source = str(MODEL_FILE)

    frame = read_input_csv(args.input)
    x_new = prepare_features(frame, params, features)
    predictions = model.predict(x_new)
    probabilities = model.predict_proba(x_new)[:, 1]

    out = pd.DataFrame(
        {
            "row_id": range(len(frame)),
            "prediction": [int(p) for p in predictions],
            "income_pred": [">50K" if int(p) == 1 else "<=50K" for p in predictions],
            "probability": [round(float(prob), 4) for prob in probabilities],
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"predict    модель: {source}; предсказано {len(out)} строк -> {args.output}")


if __name__ == "__main__":
    main()
