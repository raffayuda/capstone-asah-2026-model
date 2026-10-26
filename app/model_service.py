"""Pemuatan model dan logika inferensi.

Model dimuat SEKALI saat aplikasi start (lihat `get_model_service`), bukan pada
setiap request. Jika artefak model belum ada, layanan tetap dapat berjalan untuk
`/health` tetapi mengembalikan error yang jelas untuk `/classify`.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import joblib

from src import config
from src.preprocessing import normalize_text

logger = logging.getLogger("model-service")


class ModelNotAvailableError(RuntimeError):
    """Dilempar saat artefak model belum tersedia atau gagal dimuat."""


class InvalidInputError(ValueError):
    """Dilempar saat input teks tidak memenuhi aturan validasi."""


class ModelService:
    """Wrapper tipis di atas pipeline scikit-learn yang tersimpan."""

    def __init__(
        self,
        model_path: Path | str,
        metadata_path: Path | str | None = None,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        max_text_length: int = config.MAX_TEXT_LENGTH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path) if metadata_path else config.METADATA_PATH
        self.confidence_threshold = float(confidence_threshold)
        self.max_text_length = int(max_text_length)
        self._lock = threading.Lock()
        self._pipeline = None
        self._metadata: dict[str, Any] = {}
        self._load()

    # --- Pemuatan ---------------------------------------------------------
    def _load(self) -> None:
        if self.model_path == config.MODEL_PATH and not self.model_path.exists():
            # Jika artefak model default belum ada (misal di Render saat repo baru di-clone tanpa file models/*.joblib),
            # latih model secara otomatis dari dataset raw sebelum melayani request.
            if config.TRAIN_DATASET_PATH.exists():
                try:
                    logger.info("Artefak model tidak ditemukan di %s. Melatih model secara otomatis...", self.model_path)
                    from src.train import main as train_main
                    train_main()
                except Exception as exc:
                    logger.warning("Gagal melatih model otomatis saat startup: %s", exc)

        if not self.model_path.exists():
            self._pipeline = None
            return

        self._pipeline = joblib.load(self.model_path)

        if self.metadata_path.exists():
            try:
                self._metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._metadata = {}

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def labels(self) -> list[str]:
        return list(self._metadata.get("labels", config.LABELS))

    @property
    def model_version(self) -> str:
        return str(self._metadata.get("model_version", config.MODEL_VERSION))

    # --- Inferensi --------------------------------------------------------
    def validate_text(self, text: Any) -> str:
        if text is None:
            raise InvalidInputError("Field 'text' wajib diisi.")
        if not isinstance(text, str):
            raise InvalidInputError("Field 'text' harus berupa string.")

        value = text.strip()
        if not value:
            raise InvalidInputError("Field 'text' tidak boleh kosong atau hanya berisi spasi.")
        if len(value) > self.max_text_length:
            raise InvalidInputError(
                f"Field 'text' melebihi batas maksimum {self.max_text_length} karakter."
            )
        return value

    def classify(self, text: str) -> dict[str, Any]:
        value = self.validate_text(text)
        if self._pipeline is None:
            raise ModelNotAvailableError(
                "Model belum tersedia. Latih model dengan: python -m src.train"
            )

        normalized = normalize_text(value)
        with self._lock:
            probabilities = self._pipeline.predict_proba([normalized])[0]
            classes = list(self._pipeline.classes_)

        best_index = int(probabilities.argmax())
        label = str(classes[best_index])
        confidence = float(probabilities[best_index])

        # Confidence model = probabilitas kelas, bukan probabilitas kebenaran
        # yang terkalibrasi. Dipakai hanya sebagai ambang keputusan.
        needs_clarification = confidence < self.confidence_threshold

        ranked = sorted(
            ({"label": str(c), "confidence": round(float(p), 4)} for c, p in zip(classes, probabilities)),
            key=lambda item: item["confidence"],
            reverse=True,
        )

        return {
            "text": value,
            "normalized_text": normalized,
            "label": label,
            "confidence": round(confidence, 4),
            "needs_clarification": needs_clarification,
            "next_action": (
                config.NEXT_ACTION_CLARIFY if needs_clarification else config.NEXT_ACTION_CONTINUE
            ),
            "threshold": self.confidence_threshold,
            "model_version": self.model_version,
            "alternatives": ranked[:3],
        }

    def info(self) -> dict[str, Any]:
        metrics = self._metadata.get("test_metrics", {})
        dataset = self._metadata.get("dataset", {})
        return {
            "model_version": self.model_version,
            "model_loaded": self.is_loaded,
            "algorithm": self._metadata.get("selected_model", "tfidf_word12_logreg"),
            "labels": self.labels,
            "label_descriptions": config.LABEL_DESCRIPTIONS,
            "confidence_threshold": self.confidence_threshold,
            "max_text_length": self.max_text_length,
            "trained_at": self._metadata.get("trained_at"),
            "dataset": {
                "total_rows": dataset.get("total_rows"),
                "per_class": dataset.get("per_class"),
                "is_synthetic": dataset.get("is_synthetic", True),
            },
            "test_metrics": {
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "weighted_f1": metrics.get("weighted_f1"),
            },
            "disclaimer": (
                "Prediksi berasal dari model yang dilatih pada dataset sintetis. "
                "Label hanya menentukan konteks percakapan; harga, alamat, dan jam "
                "operasional harus diambil dari database depot, bukan dari model ini."
            ),
        }


_service_singleton: ModelService | None = None
_singleton_lock = threading.Lock()


def get_model_service() -> ModelService:
    """Ambil instance ModelService tunggal (dibuat sekali per proses)."""

    global _service_singleton
    if _service_singleton is None:
        with _singleton_lock:
            if _service_singleton is None:
                import os

                model_path = Path(os.getenv("MODEL_PATH", str(config.MODEL_PATH)))
                metadata_path = Path(os.getenv("MODEL_METADATA_PATH", str(config.METADATA_PATH)))
                threshold = float(os.getenv("CONFIDENCE_THRESHOLD", str(config.CONFIDENCE_THRESHOLD)))
                max_len = int(os.getenv("MAX_TEXT_LENGTH", str(config.MAX_TEXT_LENGTH)))
                _service_singleton = ModelService(
                    model_path=model_path,
                    metadata_path=metadata_path,
                    confidence_threshold=threshold,
                    max_text_length=max_len,
                )
    return _service_singleton


def reset_model_service() -> None:
    """Reset singleton. Dipakai oleh pengujian."""

    global _service_singleton
    _service_singleton = None
