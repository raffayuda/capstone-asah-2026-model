"""Pengujian kontrak HTTP API.

CATATAN: lolosnya pengujian ini hanya membuktikan kontrak API berjalan, BUKAN
bahwa model akurat. Kualitas model dievaluasi terpisah lewat `src/train.py`
(metrics.json, classification_report.txt, holdout_report.txt).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import model_service as model_service_module
from app.main import app
from src import config

MODEL_READY = config.MODEL_PATH.exists()
requires_model = pytest.mark.skipif(
    not MODEL_READY,
    reason="Model belum dilatih. Jalankan: python -m src.train",
)

CATEGORY_EXAMPLES = {
    "harga_produk": "berapa harga galon isi ulang",
    "pemesanan": "saya mau pesan dua galon",
    "jam_operasional": "depot buka sampai jam berapa",
    "keluhan": "pesanan saya belum sampai",
    "informasi_umum": "alamat depotnya di mana",
    "lainnya": "halo selamat pagi",
}


@pytest.fixture(autouse=True)
def _fresh_service():
    """Pastikan singleton model di-reset tiap test agar env tidak bocor antar test."""

    model_service_module.reset_model_service()
    yield
    model_service_module.reset_model_service()


@pytest.fixture
def client():
    return TestClient(app)


def test_root_returns_service_overview(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["docs"] == "/docs"
    assert body["health"] == "/health"
    assert body["model_loaded"] is MODEL_READY
    assert isinstance(body["endpoints"], list)


def test_health_reports_model_state(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert isinstance(body["model_loaded"], bool)
    assert body["model_loaded"] is MODEL_READY


@requires_model
def test_model_info_returns_labels_and_metrics(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert set(body["labels"]) == set(config.LABELS)
    assert body["test_metrics"]["macro_f1"] is not None
    assert "disclaimer" in body


@requires_model
@pytest.mark.parametrize("label,text", list(CATEGORY_EXAMPLES.items()))
def test_classify_returns_valid_response_shape(client, label, text):
    response = client.post("/classify", json={"text": text})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == text
    assert body["label"] in config.LABELS
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["needs_clarification"], bool)
    assert body["next_action"] in {"continue_to_gemini", "ask_clarification"}
    # Konsistensi internal: keputusan harus sejalan dengan ambang.
    if body["confidence"] < body["threshold"]:
        assert body["needs_clarification"] is True
        assert body["next_action"] == "ask_clarification"


@requires_model
def test_classify_rejects_empty_text(client):
    response = client.post("/classify", json={"text": ""})
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "INVALID_INPUT"


@requires_model
def test_classify_rejects_whitespace_only(client):
    response = client.post("/classify", json={"text": "    "})
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "INVALID_INPUT"


@requires_model
def test_classify_rejects_overlong_text(client):
    long_text = "galon " * (config.MAX_TEXT_LENGTH + 5)
    response = client.post("/classify", json={"text": long_text})
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "INVALID_INPUT"


def test_classify_rejects_missing_field(client):
    response = client.post("/classify", json={})
    assert response.status_code == 422


def test_classify_returns_503_when_model_missing(client, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "tidak-ada.joblib"))
    model_service_module.reset_model_service()

    response = client.post("/classify", json={"text": "berapa harga galon"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "MODEL_NOT_AVAILABLE"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
