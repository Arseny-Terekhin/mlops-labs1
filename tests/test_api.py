from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import MODEL_FILE, app

client = TestClient(app)

RECORD = {
    "age": 42,
    "workclass": "Private",
    "education_num": 13,
    "marital_status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital_gain": 5000,
    "capital_loss": 0,
    "hours_per_week": 45,
    "native_country": "United-States",
}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.skipif(
    not MODEL_FILE.exists(),
    reason="модель не обучена: сначала dvc repro",
)
def test_predict_returns_class_and_probability() -> None:
    response = client.post("/predict", json={"records": [RECORD, RECORD]})
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["predictions"]) == 2
    assert set(payload["predictions"]) <= {0, 1}
    assert all(0.0 <= prob <= 1.0 for prob in payload["probabilities"])


def test_invalid_age_is_rejected() -> None:
    bad = dict(RECORD, age=250)
    response = client.post("/predict", json={"records": [bad]})
    assert response.status_code == 422


def test_invalid_sex_is_rejected() -> None:
    bad = dict(RECORD, sex="Unknown")
    response = client.post("/predict", json={"records": [bad]})
    assert response.status_code == 422
