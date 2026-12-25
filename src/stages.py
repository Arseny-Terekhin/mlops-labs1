from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src import tracking
from src.data import TEST, TRAIN, load_params, read_features

MODEL_OUT = Path("models/model.joblib")
METRICS_OUT = Path("reports/metrics.json")


def make_model(train_params: dict[str, Any], features_frame: pd.DataFrame) -> Pipeline:
    seed = int(train_params["seed"])
    name = train_params["model"]
    if name == "random_forest":
        classifier: Any = RandomForestClassifier(
            n_estimators=int(train_params["n_estimators"]),
            max_depth=int(train_params["max_depth"]),
            min_samples_leaf=int(train_params["min_samples_leaf"]),
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            n_estimators=int(train_params["n_estimators"]),
            max_depth=int(train_params["max_depth"]),
            min_samples_leaf=int(train_params["min_samples_leaf"]),
            learning_rate=float(train_params["learning_rate"]),
            random_state=seed,
        )
    else:
        raise ValueError(f"неизвестная модель: {name}")
    categorical = list(features_frame.select_dtypes(exclude="number").columns)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    preprocess = ColumnTransformer(
        [("cat", encoder, categorical)],
        remainder="passthrough",
    )
    return Pipeline([("prep", preprocess), ("clf", classifier)])


def train() -> None:
    params = load_params()
    train_params = params["train"]
    x_train, y_train = read_features(TRAIN)
    tracking.start_run(params["mlflow"]["experiment"], dict(train_params))
    model = make_model(train_params, x_train)
    model.fit(x_train, y_train)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(x_train.columns)}, MODEL_OUT)
    tracking.log_model(model, list(x_train.columns), x_train.head(50))
    print(f"train      обучено: {train_params['model']} на {len(x_train)} строках")


def evaluate() -> dict[str, float | int]:
    params = load_params()
    min_value = float(params["evaluate"]["min_roc_auc"])
    bundle = joblib.load(MODEL_OUT)
    model, features = bundle["model"], bundle["features"]
    x_test, y_test = read_features(TEST)
    x_test = x_test[features]
    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    metrics: dict[str, float | int] = {
        "roc_auc": round(float(roc_auc_score(y_test, probability)), 4),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted)), 4),
        "recall": round(float(recall_score(y_test, predicted)), 4),
        "f1": round(float(f1_score(y_test, predicted)), 4),
        "n_test": int(len(x_test)),
    }
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    tracking.log_metrics({k: float(v) for k, v in metrics.items() if k != "n_test"})
    print(f"evaluate   метрики: {metrics}")
    if float(metrics["roc_auc"]) < min_value:
        raise ValueError(f"ROC-AUC {metrics['roc_auc']} ниже порога {min_value}")
    return metrics


def run() -> dict[str, float | int]:
    train()
    return evaluate()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "evaluate", "run"])
    args = parser.parse_args()
    if args.action == "train":
        train()
    elif args.action == "evaluate":
        evaluate()
    else:
        run()


if __name__ == "__main__":
    main()
