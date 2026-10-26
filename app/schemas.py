"""Skema request/response FastAPI (Pydantic v2)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(
        ...,
        description="Pesan pelanggan yang akan diklasifikasikan.",
        examples=["Berapa harga galon isi ulang?"],
    )


class AlternativeLabel(BaseModel):
    label: str
    confidence: float


class ClassifyResponse(BaseModel):
    text: str
    normalized_text: str
    label: str
    confidence: float
    needs_clarification: bool
    next_action: str
    threshold: float
    model_version: str
    alternatives: list[AlternativeLabel] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class DatasetInfo(BaseModel):
    total_rows: int | None = None
    per_class: dict[str, int] | None = None
    is_synthetic: bool = True


class TestMetrics(BaseModel):
    accuracy: float | None = None
    macro_f1: float | None = None
    weighted_f1: float | None = None


class ModelInfoResponse(BaseModel):
    model_version: str
    model_loaded: bool
    algorithm: str
    labels: list[str]
    label_descriptions: dict[str, str]
    confidence_threshold: float
    max_text_length: int
    trained_at: str | None = None
    dataset: DatasetInfo | None = None
    test_metrics: TestMetrics | None = None
    disclaimer: str


class ErrorDetail(BaseModel):
    code: str
    message: str
