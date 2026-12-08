"""Skema request/response FastAPI (Pydantic v2)."""

from __future__ import annotations

from typing import Literal, Optional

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
    depot_models_loaded: dict[str, bool] | None = None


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


class DeliveryEtaRequest(BaseModel):
    distance_km: float = Field(..., ge=0.1, le=50.0)
    weather: Literal["Clear", "Rainy", "Foggy", "Windy", "Snowy"] = "Clear"
    traffic_level: Literal["Low", "Medium", "High"] = "Low"
    time_of_day: Literal["Morning", "Afternoon", "Evening", "Night"] = "Morning"
    vehicle_type: Literal["Bike", "Scooter", "Car"] = "Scooter"
    preparation_time_min: float = Field(10.0, ge=1.0, le=120.0)
    courier_experience_yrs: float = Field(3.0, ge=0.0, le=30.0)


class DeliveryEtaResponse(BaseModel):
    estimated_minutes: int
    min_minutes: int
    max_minutes: int
    selected_model: str
    mae_minutes: float


class WaterQualityRequest(BaseModel):
    ph: Optional[float] = Field(None, ge=0.0, le=14.0)
    tds_ppm: Optional[float] = Field(None, ge=0.0, le=100000.0)
    turbidity_ntu: Optional[float] = Field(None, ge=0.0, le=100.0)
    hardness: Optional[float] = Field(None, ge=0.0, le=1000.0)
    chloramines: Optional[float] = Field(None, ge=0.0, le=50.0)
    sulfate: Optional[float] = Field(None, ge=0.0, le=1000.0)
    conductivity: Optional[float] = Field(None, ge=0.0, le=2000.0)
    organic_carbon: Optional[float] = Field(None, ge=0.0, le=100.0)
    trihalomethanes: Optional[float] = Field(None, ge=0.0, le=300.0)
    filter_usage_ratio: Optional[float] = Field(None, ge=0.0, le=5.0)
    image_base64: Optional[str] = None


class WaterImagePrediction(BaseModel):
    visual_label: Literal["CLEAN", "DIRTY", "UNCERTAIN"]
    clean_probability: float
    dirty_probability: float
    stats: dict[str, float]
    backbone: Optional[str] = None


class WaterTabularPrediction(BaseModel):
    potable_probability: float
    predicted_potable: bool
    measured_features: list[str]
    imputed_features: list[str]


class WaterQualityResponse(BaseModel):
    risk_status: Literal["AMAN", "WASPADA", "PERLU_TINDAKAN"]
    reasons: list[str]
    recommended_action: str
    tabular_prediction: Optional[WaterTabularPrediction] = None
    image_prediction: Optional[WaterImagePrediction] = None


class RagChunkInput(BaseModel):
    chunk_id: str = Field(..., min_length=1, max_length=120)
    source_type: str = Field(..., min_length=1, max_length=60)
    source_id: Optional[str] = Field(None, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=4000)
    embedding: list[float] = Field(..., min_length=1)


class RagSyncRequest(BaseModel):
    version_hash: Optional[str] = Field(None, max_length=128)
    chunks: list[RagChunkInput] = Field(default_factory=list)


class RagSyncResponse(BaseModel):
    vector_backend: str
    index_type: str
    indexed: bool
    total_chunks: int
    dimension: Optional[int] = None
    version_hash: Optional[str] = None


class RagSearchRequest(BaseModel):
    query_embedding: list[float] = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=20)
    source_types: Optional[list[str]] = None


class RagMatch(BaseModel):
    chunk_id: str
    source_type: str
    source_id: Optional[str] = None
    title: str
    content: str
    score: float


class RagSearchResponse(BaseModel):
    indexed: bool
    vector_backend: str
    dimension: Optional[int] = None
    version_hash: Optional[str] = None
    matches: list[RagMatch] = Field(default_factory=list)
