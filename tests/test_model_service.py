"""Pengujian unit untuk ModelService: validasi input, ambang confidence, dan
penanganan kondisi model belum tersedia.
"""

from __future__ import annotations

import pytest

from app.model_service import InvalidInputError, ModelNotAvailableError, ModelService
from src import config

MODEL_READY = config.MODEL_PATH.exists()
requires_model = pytest.mark.skipif(
    not MODEL_READY,
    reason="Model belum dilatih. Jalankan: python -m src.train",
)


def make_service(**overrides) -> ModelService:
    params = {
        "model_path": config.MODEL_PATH,
        "metadata_path": config.METADATA_PATH,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "max_text_length": config.MAX_TEXT_LENGTH,
    }
    params.update(overrides)
    return ModelService(**params)


# --- Kondisi model belum tersedia -----------------------------------------
def test_service_reports_not_loaded_when_path_missing(tmp_path):
    service = make_service(model_path=tmp_path / "belum-ada.joblib")
    assert service.is_loaded is False
    with pytest.raises(ModelNotAvailableError):
        service.classify("berapa harga galon")


def test_validate_text_rejects_blank_input():
    service = make_service(model_path="__tidak_penting__")
    with pytest.raises(InvalidInputError):
        service.validate_text("")
    with pytest.raises(InvalidInputError):
        service.validate_text("   \t  ")
    with pytest.raises(InvalidInputError):
        service.validate_text(None)
    with pytest.raises(InvalidInputError):
        service.validate_text(12345)


def test_validate_text_rejects_overlong_input():
    service = make_service(model_path="__tidak_penting__", max_text_length=10)
    with pytest.raises(InvalidInputError):
        service.validate_text("galon" * 5)
    assert service.validate_text("galon") == "galon"


# --- Perilaku dengan model terlatih ---------------------------------------
@requires_model
def test_threshold_high_forces_clarification():
    """Dengan ambang 1.01 (mustahil tercapai), semua prediksi perlu klarifikasi."""

    service = make_service(confidence_threshold=1.01)
    result = service.classify("berapa harga galon isi ulang")
    assert result["needs_clarification"] is True
    assert result["next_action"] == "ask_clarification"


@requires_model
def test_threshold_zero_never_asks_clarification():
    service = make_service(confidence_threshold=0.0)
    result = service.classify("berapa harga galon isi ulang")
    assert result["needs_clarification"] is False
    assert result["next_action"] == "continue_to_gemini"


@requires_model
def test_classify_returns_ranked_alternatives():
    service = make_service()
    result = service.classify("depot buka sampai jam berapa")
    assert result["label"] in config.LABELS
    assert result["alternatives"]
    confidences = [item["confidence"] for item in result["alternatives"]]
    assert confidences == sorted(confidences, reverse=True)


@requires_model
def test_classify_strips_surrounding_whitespace():
    service = make_service()
    result = service.classify("   berapa harga galon   ")
    assert result["text"] == "berapa harga galon"
