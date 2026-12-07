"""Konfigurasi terpusat untuk pipeline training dan evaluasi.

Semua path dihitung relatif terhadap root project (folder yang berisi `src/`,
`app/`, `data/`, `models/`, dan `reports/`) supaya script dapat dijalankan dari
direktori mana pun.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Path project ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_DATASET_PATH = RAW_DATA_DIR / "dataset.csv"
HOLDOUT_DATASET_PATH = RAW_DATA_DIR / "dataset_holdout.csv"
DELIVERY_DATASET_PATH = RAW_DATA_DIR / "delivery" / "Food_Delivery_Times.csv"
WATER_TABULAR_DATASET_PATH = RAW_DATA_DIR / "water-tabular" / "water_potability.csv"
WATER_IMAGES_DIR = RAW_DATA_DIR / "water-images"
WATER_TURBIDITY_DIR = RAW_DATA_DIR / "watur"
TURBIDITY_MANIFEST_PATH = PROCESSED_DATA_DIR / "turbidity_manifest.csv"

MODEL_PATH = MODELS_DIR / "classifier.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
DELIVERY_MODEL_PATH = MODELS_DIR / "delivery_eta.joblib"
WATER_TABULAR_MODEL_PATH = MODELS_DIR / "water_tabular.joblib"
WATER_IMAGE_MODEL_PATH = MODELS_DIR / "water_image.joblib"
WATER_TURBIDITY_MODEL_PATH = MODELS_DIR / "water_turbidity.joblib"
MOBILENET_ONNX_PATH = MODELS_DIR / "mobilenet_v3_small.onnx"
DEPOT_ML_METRICS_PATH = REPORTS_DIR / "depot_ml_metrics.json"
TURBIDITY_METRICS_PATH = REPORTS_DIR / "turbidity_metrics.json"

METRICS_PATH = REPORTS_DIR / "metrics.json"
REPORT_TEXT_PATH = REPORTS_DIR / "classification_report.txt"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
HOLDOUT_REPORT_PATH = REPORTS_DIR / "holdout_report.txt"
THRESHOLD_ANALYSIS_PATH = REPORTS_DIR / "threshold_analysis.json"

# --- Label -----------------------------------------------------------------
# Urutan label tidak memengaruhi hasil, tetapi dijaga tetap agar artefak
# (metadata, laporan) konsisten antar run. Ubah di sini jika kategori berubah.
LABELS = [
    "harga_produk",
    "pemesanan",
    "jam_operasional",
    "keluhan",
    "informasi_umum",
    "lainnya",
]

LABEL_DESCRIPTIONS = {
    "harga_produk": "Menanyakan harga produk atau layanan.",
    "pemesanan": "Bermaksud memesan atau menanyakan cara pemesanan.",
    "jam_operasional": "Menanyakan jam buka, jam tutup, atau jadwal layanan.",
    "keluhan": "Menyampaikan keluhan terhadap produk atau layanan.",
    "informasi_umum": "Menanyakan alamat, layanan, atau informasi depot lainnya.",
    "lainnya": "Pesan di luar kategori lain: sapaan, obrolan, atau tidak jelas.",
}

# --- Parameter eksperimen --------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2

# Konfigurasi model yang dibandingkan (lihat PRD Capstone: minimal dua
# model/konfigurasi dilatih dengan metrik yang sama).
MODEL_VERSION = os.getenv("MODEL_VERSION", "0.1.0")

# --- Parameter serving (dibaca juga oleh app) ------------------------------
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "500"))

# Nilai `next_action` pada respons /classify. Default tetap sesuai kontrak awal
# di PROMPT-MODEL.md. Ubah bila tahap generatif bukan Gemini, misalnya menjadi
# "continue_to_openrouter".
NEXT_ACTION_CONTINUE = os.getenv("NEXT_ACTION_CONTINUE", "continue_to_gemini")
NEXT_ACTION_CLARIFY = os.getenv("NEXT_ACTION_CLARIFY", "ask_clarification")


def ensure_dirs() -> None:
    """Pastikan folder keluaran tersedia sebelum menulis artefak."""

    for directory in (PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
