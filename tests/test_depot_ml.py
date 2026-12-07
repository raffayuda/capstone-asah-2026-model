import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _make_png_base64(color: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (64, 64), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_depot_model_info_loaded() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    depot_models = res.json()["depot_models_loaded"]
    assert depot_models["delivery_eta"] is True
    assert depot_models["water_tabular"] is True
    assert depot_models["water_image"] is True

    info = client.get("/depot-model-info")
    assert info.status_code == 200
    payload = info.json()
    assert payload["delivery_eta"]["selected_model"] is not None
    assert payload["water_image"]["backbone"] == "mobilenet_v3_small+color"
    assert payload["water_image"]["feature_dim"] == 596
    assert payload["water_image"]["selection_criterion"] == "cross_dataset_mean_macro_f1"
    assert payload["water_image"]["cross_dataset_metrics"] is not None
    assert payload["water_image"]["similarity_audit"] is not None


def test_predict_delivery_eta() -> None:
    short = client.post(
        "/predict-delivery-eta",
        json={
            "distance_km": 1.5,
            "weather": "Clear",
            "traffic_level": "Low",
            "time_of_day": "Morning",
            "vehicle_type": "Scooter",
            "preparation_time_min": 6,
            "courier_experience_yrs": 4,
        },
    )
    assert short.status_code == 200

    far = client.post(
        "/predict-delivery-eta",
        json={
            "distance_km": 15.0,
            "weather": "Rainy",
            "traffic_level": "High",
            "time_of_day": "Evening",
            "vehicle_type": "Bike",
            "preparation_time_min": 15,
            "courier_experience_yrs": 1,
        },
    )
    assert far.status_code == 200
    assert far.json()["estimated_minutes"] > short.json()["estimated_minutes"]


def test_predict_water_quality_tabular_and_image() -> None:
    clean_b64 = _make_png_base64((225, 240, 250))
    ok = client.post(
        "/predict-water-quality",
        json={
            "ph": 7.2,
            "tds_ppm": 45,
            "filter_usage_ratio": 0.3,
            "image_base64": clean_b64,
        },
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["risk_status"] == "AMAN"
    assert data["tabular_prediction"] is not None
    assert data["image_prediction"] is not None
    assert data["image_prediction"]["backbone"] == "mobilenet_v3_small+color"
