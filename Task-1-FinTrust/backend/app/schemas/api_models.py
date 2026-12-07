"""Pydantic request/response schemas."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    active_run_id: str | None = None
    champion: str | None = None
    version: str
    disclaimer: str


class UploadResponse(BaseModel):
    dataset_id: str
    name: str
    validation: dict[str, Any]
    profile: dict[str, Any]


class TrainOptions(BaseModel):
    dataset_id: str
    models: list[Literal["logistic_regression", "random_forest", "xgboost"]] = Field(
        default=["logistic_regression", "random_forest", "xgboost"]
    )
    n_trials: int = Field(default=10, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    val_size: float = Field(default=0.2, ge=0.1, le=0.4)
    calibrate: bool = True


class TrainStartResponse(BaseModel):
    run_id: str
    status: str


class PredictionRequest(BaseModel):
    features: dict[str, float | None] = Field(
        description="Canonical feature values (e.g. income, credit_limit, delinq_0...)."
    )
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    prediction_id: str
    probability: float
    risk_band: str
    threshold: float
    above_threshold: bool
    run_id: str
    human_review_notice: str
