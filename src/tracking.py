from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

RUN_ID_FILE = Path("reports/run_id.txt")
MODEL_URI_FILE = Path("reports/model_uri.txt")


def enabled() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def _run_id() -> str:
    return RUN_ID_FILE.read_text(encoding="utf-8").strip()


def start_run(experiment: str, params: dict[str, Any]) -> str | None:
    if not enabled():
        return None
    import mlflow

    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.set_tag("source", "pipeline")
        mlflow.log_params(params)
    RUN_ID_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUN_ID_FILE.write_text(run.info.run_id, encoding="utf-8")
    return run.info.run_id


def log_metrics(metrics: dict[str, float]) -> None:
    if not enabled() or not RUN_ID_FILE.exists():
        return
    import mlflow

    with mlflow.start_run(run_id=_run_id()):
        mlflow.log_metrics(metrics)


def log_model(model: Any, features: list[str], example: pd.DataFrame) -> None:
    if not enabled() or not RUN_ID_FILE.exists():
        return
    import cloudpickle
    import mlflow
    import sklearn
    from mlflow.models import infer_signature

    sample = example[features]
    signature = infer_signature(sample, model.predict(sample))
    requirements = [
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pd.__version__}",
        f"cloudpickle=={cloudpickle.__version__}",
    ]
    with mlflow.start_run(run_id=_run_id()):
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=sample.head(3),
            serialization_format="cloudpickle",
            pip_requirements=requirements,
        )
    MODEL_URI_FILE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_URI_FILE.write_text(info.model_uri, encoding="utf-8")
