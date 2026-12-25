from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.data import load_params
from src.predict import MODEL_FILE, load_local, prepare_features

app = FastAPI(title="Adult Income — прогноз дохода >50K", version="1.0")


class Observation(BaseModel):
    age: int = Field(ge=0, le=120)
    workclass: str = Field(min_length=1)
    education_num: int = Field(ge=1, le=16)
    marital_status: str = Field(min_length=1)
    occupation: str = Field(min_length=1)
    relationship: str = Field(min_length=1)
    race: str = Field(min_length=1)
    sex: Literal["Female", "Male"]
    capital_gain: int = Field(ge=0)
    capital_loss: int = Field(ge=0)
    hours_per_week: int = Field(ge=1, le=168)
    native_country: str = Field(min_length=1)


class PredictRequest(BaseModel):
    records: list[Observation] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[int]
    probabilities: list[float]
    model_version: str


@lru_cache(maxsize=1)
def get_model() -> tuple[Any, list[str]]:
    return load_local(MODEL_FILE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    params = load_params()
    model, features = get_model()
    frame = pd.DataFrame([record.model_dump() for record in request.records])
    x_new = prepare_features(frame, params, features)
    predictions = model.predict(x_new)
    probabilities = model.predict_proba(x_new)[:, 1]
    return PredictResponse(
        predictions=[int(p) for p in predictions],
        probabilities=[round(float(prob), 4) for prob in probabilities],
        model_version=str(MODEL_FILE),
    )
