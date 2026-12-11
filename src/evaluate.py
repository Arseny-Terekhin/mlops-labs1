from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from src.utils import ensure_parent, get_logger, load_params

log = get_logger("evaluate")

FEATURES = Path("data/features/test.csv")
MODEL = Path("models/model.joblib")
METRICS_OUT = Path("reports/metrics.json")
PLOT_OUT = Path("reports/plots/roc.csv")


def main() -> None:
    params = load_params()
    target = params["data"]["target"]
    min_roc_auc = float(params["evaluate"]["min_roc_auc"])

    bundle = joblib.load(MODEL)
    model, feature_names = bundle["model"], bundle["features"]

    frame = pd.read_csv(FEATURES)
    x_test = frame[feature_names]
    y_test = frame[target]
    y_pred = model.predict(x_test)
    y_score = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "n_test": int(len(frame)),
    }
    ensure_parent(METRICS_OUT).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    fpr, tpr, _ = roc_curve(y_test, y_score)
    curve = pd.DataFrame({"fpr": fpr, "tpr": tpr}).round(4).drop_duplicates()
    curve.to_csv(ensure_parent(PLOT_OUT), index=False)

    log.info("метрики: %s", metrics)
    if metrics["roc_auc"] < min_roc_auc:
        log.error("ROC-AUC = %.4f ниже порога %.2f", metrics["roc_auc"], min_roc_auc)
        sys.exit(1)


if __name__ == "__main__":
    main()
