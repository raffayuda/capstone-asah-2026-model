"""REST API layanan Machine Learning & NLP Depot Air Minum Tirta Mandiri.

Menjalankan:
    uvicorn app.main:app --reload --port 8000

Endpoint:
    GET  /                       ringkasan layanan & tautan dokumentasi (/docs)
    GET  /health                 status layanan & kesiapan keempat model
    GET  /model-info             versi model NLP, label, dan metrik evaluasi
    POST /classify               klasifikasi intent pesan pelanggan (NLP)
    GET  /depot-model-info       ringkasan model ETA, kualitas air tabular & visual
    POST /predict-delivery-eta   prediksi estimasi waktu pengantaran (Ridge)
    POST /predict-water-quality  evaluasi potabilitas air tabular & foto (MobileNetV3)
"""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, HTTPException, status

from app.depot_ml_service import DepotMlService, get_depot_ml_service
from app.model_service import (
    InvalidInputError,
    ModelNotAvailableError,
    ModelService,
    get_model_service,
)
from app.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    DeliveryEtaRequest,
    DeliveryEtaResponse,
    ErrorDetail,
    HealthResponse,
    ModelInfoResponse,
    WaterQualityRequest,
    WaterQualityResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("message-classifier")

app = FastAPI(
    title="Tirta Mandiri AI & Machine Learning API",
    description=(
        "REST API terpadu untuk 4 model ML Depot Air Minum Tirta Mandiri: "
        "(1) Klasifikasi intent pesan pelanggan (TF-IDF + Logistic Regression) sebelum LangGraph/OpenRouter, "
        "(2) Prediksi Delivery ETA (Ridge), (3) Potabilitas air tabular (ExtraTrees), "
        "dan (4) Inspeksi visual sampel air (MobileNetV3-Small ONNX + RandomForest)."
    ),
    version="0.1.0",
)


def _service() -> ModelService:
    return get_model_service()


def _depot_ml() -> DepotMlService:
    return get_depot_ml_service()


@app.get("/", tags=["system"])
def root(service: ModelService = Depends(_service)) -> dict:
    try:
        depot_statuses = _depot_ml().status()
    except Exception:
        depot_statuses = {"delivery_eta": False, "water_tabular": False, "water_image": False}

    return {
        "service": "Tirta Mandiri AI & Machine Learning API",
        "status": "ok" if service.is_loaded else "degraded",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "model_loaded": service.is_loaded,
        "depot_models_loaded": depot_statuses,
        "endpoints": [
            "GET /health",
            "GET /model-info",
            "POST /classify",
            "GET /depot-model-info",
            "POST /predict-delivery-eta",
            "POST /predict-water-quality",
        ],
    }


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(service: ModelService = Depends(_service)) -> HealthResponse:
    depot_statuses = None
    try:
        depot_statuses = _depot_ml().status()
    except Exception:
        depot_statuses = {"delivery_eta": False, "water_tabular": False, "water_image": False}

    return HealthResponse(
        status="ok" if service.is_loaded else "degraded",
        model_loaded=service.is_loaded,
        model_version=service.model_version if service.is_loaded else None,
        depot_models_loaded=depot_statuses,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
def model_info(service: ModelService = Depends(_service)) -> ModelInfoResponse:
    info = service.info()
    if not info["model_loaded"]:
        info["disclaimer"] = (
            "Model belum tersedia. Latih model terlebih dahulu dengan: python -m src.train"
        )
    return ModelInfoResponse(**info)


@app.post(
    "/classify",
    response_model=ClassifyResponse,
    responses={
        400: {"model": ErrorDetail, "description": "Input tidak valid"},
        422: {"model": ErrorDetail, "description": "Body request tidak sesuai skema"},
        503: {"model": ErrorDetail, "description": "Model belum tersedia"},
    },
    tags=["classification"],
)
def classify(payload: ClassifyRequest, service: ModelService = Depends(_service)) -> ClassifyResponse:
    try:
        result = service.classify(payload.text)
    except InvalidInputError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_INPUT", "message": str(exc)},
        ) from exc
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "MODEL_NOT_AVAILABLE", "message": str(exc)},
        ) from exc

    logger.info(
        "classify label=%s confidence=%.4f needs_clarification=%s",
        result["label"],
        result["confidence"],
        result["needs_clarification"],
    )
    return ClassifyResponse(**result)


@app.get("/depot-model-info", tags=["depot-ml"])
def depot_model_info(depot_ml: DepotMlService = Depends(_depot_ml)) -> dict:
    return depot_ml.model_info()


@app.post("/predict-delivery-eta", response_model=DeliveryEtaResponse, tags=["depot-ml"])
def predict_delivery_eta(
    payload: DeliveryEtaRequest,
    depot_ml: DepotMlService = Depends(_depot_ml),
) -> DeliveryEtaResponse:
    try:
        return depot_ml.predict_delivery_eta(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@app.post("/predict-water-quality", response_model=WaterQualityResponse, tags=["depot-ml"])
def predict_water_quality(
    payload: WaterQualityRequest,
    depot_ml: DepotMlService = Depends(_depot_ml),
) -> WaterQualityResponse:
    try:
        return depot_ml.predict_water_quality(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
