from __future__ import annotations

import base64
import logging
import threading
from typing import Any

import joblib
import pandas as pd

from app.schemas import (
    DeliveryEtaRequest,
    DeliveryEtaResponse,
    WaterImagePrediction,
    WaterQualityRequest,
    WaterQualityResponse,
    WaterTabularPrediction,
)
from src import config
from src.depot_models import (
    DELIVERY_CAT_COLS,
    DELIVERY_NUM_COLS,
    WATER_TABULAR_COLS,
    train_depot_models,
)
from src.features import extract_from_bytes, has_mobilenet_backbone

logger = logging.getLogger("depot-ml")


class DepotMlService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.delivery_artifact: dict[str, Any] | None = None
        self.water_tabular_artifact: dict[str, Any] | None = None
        self.water_image_artifact: dict[str, Any] | None = None
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        missing = (
            not config.DELIVERY_MODEL_PATH.exists()
            or not config.WATER_TABULAR_MODEL_PATH.exists()
            or not config.WATER_IMAGE_MODEL_PATH.exists()
        )
        if missing:
            logger.info("Artefak depot ML belum lengkap. Melatih model depot...")
            train_depot_models()

        if config.DELIVERY_MODEL_PATH.exists():
            self.delivery_artifact = joblib.load(config.DELIVERY_MODEL_PATH)
        if config.WATER_TABULAR_MODEL_PATH.exists():
            self.water_tabular_artifact = joblib.load(config.WATER_TABULAR_MODEL_PATH)
        if config.WATER_IMAGE_MODEL_PATH.exists():
            self.water_image_artifact = joblib.load(config.WATER_IMAGE_MODEL_PATH)
            if has_mobilenet_backbone() and not self.water_image_artifact.get("use_mobilenet"):
                logger.info("Artefak water_image versi lama terdeteksi. Melatih ulang dengan MobileNetV3...")
                train_depot_models()
                self.water_image_artifact = joblib.load(config.WATER_IMAGE_MODEL_PATH)

    def status(self) -> dict[str, bool]:
        return {
            "delivery_eta": self.delivery_artifact is not None,
            "water_tabular": self.water_tabular_artifact is not None,
            "water_image": self.water_image_artifact is not None,
        }

    def model_info(self) -> dict[str, Any]:
        return {
            "delivery_eta": (
                {
                    "selected_model": self.delivery_artifact["selected_model"],
                    "metrics": self.delivery_artifact["metrics"],
                    "rows": self.delivery_artifact["rows"],
                }
                if self.delivery_artifact
                else None
            ),
            "water_tabular": (
                {
                    "selected_model": self.water_tabular_artifact["selected_model"],
                    "metrics": self.water_tabular_artifact["metrics"],
                    "rows": self.water_tabular_artifact["rows"],
                }
                if self.water_tabular_artifact
                else None
            ),
            "water_image": (
                {
                    "selected_model": self.water_image_artifact["selected_model"],
                    "selection_criterion": self.water_image_artifact.get(
                        "selection_criterion", "internal_test_macro_f1"
                    ),
                    "backbone": self.water_image_artifact.get("backbone", "color_stats_only"),
                    "feature_dim": self.water_image_artifact.get("feature_dim", 20),
                    "metrics": self.water_image_artifact["metrics"],
                    "cross_dataset_metrics": self.water_image_artifact.get(
                        "cross_dataset_metrics"
                    ),
                    "similarity_audit": self.water_image_artifact.get("similarity_audit"),
                    "source_breakdown": self.water_image_artifact.get("source_breakdown"),
                    "train_rows": self.water_image_artifact["train_rows"],
                    "augmented_train_rows": self.water_image_artifact.get(
                        "augmented_train_rows", self.water_image_artifact["train_rows"]
                    ),
                    "test_rows": self.water_image_artifact["test_rows"],
                }
                if self.water_image_artifact
                else None
            ),
        }

    def predict_delivery_eta(self, req: DeliveryEtaRequest) -> DeliveryEtaResponse:
        if not self.delivery_artifact:
            raise RuntimeError("Model delivery ETA belum tersedia.")

        row = pd.DataFrame(
            [
                {
                    "Distance_km": req.distance_km,
                    "Preparation_Time_min": req.preparation_time_min,
                    "Courier_Experience_yrs": req.courier_experience_yrs,
                    "Weather": req.weather,
                    "Traffic_Level": req.traffic_level,
                    "Time_of_Day": req.time_of_day,
                    "Vehicle_Type": req.vehicle_type,
                }
            ],
            columns=DELIVERY_NUM_COLS + DELIVERY_CAT_COLS,
        )

        pred = float(self.delivery_artifact["pipeline"].predict(row)[0])
        mae = float(self.delivery_artifact["metrics"]["mae"])
        estimated = max(5, round(pred))
        return DeliveryEtaResponse(
            estimated_minutes=estimated,
            min_minutes=max(5, round(pred - mae)),
            max_minutes=max(estimated + 2, round(pred + mae)),
            selected_model=self.delivery_artifact["selected_model"],
            mae_minutes=round(mae, 1),
        )

    def predict_water_quality(self, req: WaterQualityRequest) -> WaterQualityResponse:
        tabular_pred: WaterTabularPrediction | None = None
        image_pred: WaterImagePrediction | None = None
        reasons: list[str] = []
        severity = 0

        if req.ph is not None:
            if req.ph < 6.0 or req.ph > 9.0:
                severity = max(severity, 2)
                reasons.append(f"pH {req.ph:.2f} di luar batas aman ekstrem (6,5–8,5).")
            elif req.ph < 6.5 or req.ph > 8.5:
                severity = max(severity, 1)
                reasons.append(f"pH {req.ph:.2f} sedikit keluar dari rentang ideal Permenkes (6,5–8,5).")
            else:
                reasons.append(f"pH {req.ph:.2f} berada dalam rentang ideal (6,5–8,5).")

        if req.tds_ppm is not None:
            if req.tds_ppm > 500:
                severity = max(severity, 2)
                reasons.append(f"TDS {req.tds_ppm:.0f} ppm melebihi ambang baku mutu air minum (500 ppm).")
            elif req.tds_ppm > 200:
                severity = max(severity, 1)
                reasons.append(f"TDS {req.tds_ppm:.0f} ppm meningkat; periksa efektivitas membran RO/filter.")
            else:
                reasons.append(f"TDS {req.tds_ppm:.0f} ppm tergolong baik (< 200 ppm).")

        if req.turbidity_ntu is not None:
            if req.turbidity_ntu > 5:
                severity = max(severity, 2)
                reasons.append(f"Kekeruhan {req.turbidity_ntu:.2f} NTU tinggi (> 5 NTU).")
            elif req.turbidity_ntu > 3:
                severity = max(severity, 1)
                reasons.append(f"Kekeruhan {req.turbidity_ntu:.2f} NTU mendekati batas (3 NTU).")

        if req.filter_usage_ratio is not None:
            pct = req.filter_usage_ratio * 100
            if req.filter_usage_ratio >= 1.0:
                severity = max(severity, 2)
                reasons.append(f"Kapasitas filter sudah mencapai {pct:.0f}% (wajib ganti/servis).")
            elif req.filter_usage_ratio >= 0.85:
                severity = max(severity, 1)
                reasons.append(f"Pemakaian filter sudah {pct:.0f}% mendekati batas kapasitas.")

        if self.water_tabular_artifact and any(
            v is not None
            for v in [
                req.ph,
                req.tds_ppm,
                req.turbidity_ntu,
                req.hardness,
                req.chloramines,
                req.sulfate,
                req.conductivity,
                req.organic_carbon,
                req.trihalomethanes,
            ]
        ):
            mapping = {
                "ph": req.ph,
                "Hardness": req.hardness,
                "Solids": req.tds_ppm,
                "Chloramines": req.chloramines,
                "Sulfate": req.sulfate,
                "Conductivity": req.conductivity,
                "Organic_carbon": req.organic_carbon,
                "Trihalomethanes": req.trihalomethanes,
                "Turbidity": req.turbidity_ntu,
            }
            measured = [col for col, val in mapping.items() if val is not None]
            imputed = [col for col, val in mapping.items() if val is None]
            medians = self.water_tabular_artifact["medians"]

            row = pd.DataFrame(
                [{col: mapping[col] if mapping[col] is not None else medians[col] for col in WATER_TABULAR_COLS}],
                columns=WATER_TABULAR_COLS,
            )
            potable_prob = float(self.water_tabular_artifact["pipeline"].predict_proba(row)[0, 1])
            tabular_pred = WaterTabularPrediction(
                potable_probability=round(potable_prob, 4),
                predicted_potable=potable_prob >= 0.5,
                measured_features=measured,
                imputed_features=imputed,
            )
            if len(measured) >= 4 and potable_prob < 0.35:
                severity = max(severity, 1)
                reasons.append(
                    f"Model ML tabular menilai probabilitas kelayakan rendah ({potable_prob * 100:.0f}%)."
                )

        if req.image_base64 and self.water_image_artifact:
            raw_b64 = req.image_base64.split(",", 1)[-1]
            raw_bytes = base64.b64decode(raw_b64)
            use_mobilenet = bool(self.water_image_artifact.get("use_mobilenet"))
            vec, stats = extract_from_bytes(raw_bytes, use_mobilenet=use_mobilenet)
            probs = self.water_image_artifact["pipeline"].predict_proba(vec.reshape(1, -1))[0]
            clean_prob = float(probs[0])
            dirty_prob = float(probs[1])
            if dirty_prob >= 0.65:
                visual_label = "DIRTY"
            elif clean_prob >= 0.65:
                visual_label = "CLEAN"
            else:
                visual_label = "UNCERTAIN"
            image_pred = WaterImagePrediction(
                visual_label=visual_label,
                clean_probability=round(clean_prob, 4),
                dirty_probability=round(dirty_prob, 4),
                stats=stats,
                backbone=self.water_image_artifact.get("backbone", "color_stats_only"),
            )
            if dirty_prob >= 0.75:
                severity = max(severity, 2)
                reasons.append(
                    f"Analisis visual foto mendeteksi air/filter keruh/kotor (skor {dirty_prob * 100:.0f}%)."
                )
            elif dirty_prob >= 0.65:
                severity = max(severity, 1)
                reasons.append(
                    f"Foto menunjukkan indikasi agak keruh/berwarna (skor {dirty_prob * 100:.0f}%)."
                )
            elif clean_prob >= 0.65:
                reasons.append(
                    f"Analisis visual foto tampak jernih (skor bersih {clean_prob * 100:.0f}%)."
                )
            else:
                reasons.append(
                    f"Analisis visual foto belum yakin (bersih {clean_prob * 100:.0f}% vs keruh {dirty_prob * 100:.0f}%); unggah foto sampel air/filter close-up agar lebih akurat."
                )

        if not reasons:
            reasons.append("Belum ada parameter atau foto yang diukur.")

        if severity == 2:
            risk_status = "PERLU_TINDAKAN"
            recommended_action = (
                "Hentikan pengisian sementara, lakukan backwash/penggantian katrid filter, lalu uji ulang pH & TDS sebelum dijual."
            )
        elif severity == 1:
            risk_status = "WASPADA"
            recommended_action = (
                "Jadwalkan backwash dan inspeksi filter dalam 1–2 hari ke depan serta pantau ulang pH & TDS."
            )
        else:
            risk_status = "AMAN"
            recommended_action = "Kualitas air & kondisi visual terpantau normal. Lanjutkan pemeriksaan rutin sesuai jadwal."

        return WaterQualityResponse(
            risk_status=risk_status,
            reasons=reasons,
            recommended_action=recommended_action,
            tabular_prediction=tabular_pred,
            image_prediction=image_pred,
        )


_depot_ml_service: DepotMlService | None = None
_depot_ml_lock = threading.Lock()


def get_depot_ml_service() -> DepotMlService:
    global _depot_ml_service
    with _depot_ml_lock:
        if _depot_ml_service is None:
            _depot_ml_service = DepotMlService()
    return _depot_ml_service
