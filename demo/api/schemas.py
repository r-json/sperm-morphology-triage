"""Pydantic v2 contracts for the SpermTriage enterprise web API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SelectivePolicyOut(BaseModel):
    score: str
    threshold: float | None
    target_accuracy: float
    delta: float
    method: str
    certified: bool


class ConformalPolicyOut(BaseModel):
    method: str
    alpha: float
    threshold: list[float | None]


class ModelSummaryOut(BaseModel):
    id: str
    display_name: str
    version: str
    dataset: str
    classes: list[str]
    backbone: str
    timm_name: str
    mode: str
    image_size: int
    preprocessing: str
    temperature: float
    selective: SelectivePolicyOut
    conformal: ConformalPolicyOut
    weights_sha256: str
    weights_available: bool
    source_run: str
    source_commit: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    intended_use: str


class ModelsResponse(BaseModel):
    software_version: str
    intended_use: str
    privacy_notice: str
    provenance_notice: str
    models: list[ModelSummaryOut]


class PredictionPayload(BaseModel):
    id: str
    filename: str
    model_id: str
    model_version: str
    software_version: str
    label: str | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    calibrated_confidence: float | None = None
    prediction_set: list[str] = Field(default_factory=list)
    defer: bool = True
    decision: str
    reason: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    image_width: int | None = None
    image_height: int | None = None
    preprocessed_png_b64: str | None = None
    gradcam_png_b64: str | None = None
    synthetic_phantom: bool = False


class GradcamResponse(BaseModel):
    model_id: str
    label: str | None
    gradcam_png_b64: str
    latency_ms: float


class ExportRowIn(BaseModel):
    filename: str
    model_id: str
    model_version: str
    label: str | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    calibrated_confidence: float | None = None
    prediction_set: list[str] = Field(default_factory=list)
    defer: bool = True
    reason: str = ""
    error: str | None = None


class ExportRequest(BaseModel):
    model_id: str
    rows: list[ExportRowIn]
    reviewer_notes: dict[str, str] = Field(default_factory=dict)
    reviewed_flags: dict[str, bool] = Field(default_factory=dict)
