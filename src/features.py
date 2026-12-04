"""Ekstraksi fitur visual dari gambar air (MobileNetV3-Small ONNX + statistik warna/tepi)."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from src import config

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - fallback jika onnxruntime belum terpasang
    ort = None  # type: ignore[assignment]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MOBILENET_EMBEDDING_DIM = 576

FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "mean_h",
    "mean_s",
    "mean_v",
    "std_h",
    "std_s",
    "std_v",
    "lum_p10",
    "lum_p50",
    "lum_p90",
    "yellowness",
    "red_green_diff",
    "blue_ratio",
    "edge_mean",
    "edge_std",
]

_ort_lock = threading.Lock()
_ort_session: Any = None


def has_mobilenet_backbone() -> bool:
    return ort is not None and config.MOBILENET_ONNX_PATH.exists()


def _get_mobilenet_session() -> Any:
    global _ort_session
    if not has_mobilenet_backbone():
        return None
    with _ort_lock:
        if _ort_session is None:
            opts = ort.SessionOptions()
            # Batasi thread & mem_pattern agar hemat RAM di Render Free Tier (512 MB)
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False
            _ort_session = ort.InferenceSession(
                str(config.MOBILENET_ONNX_PATH),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return _ort_session


def _prepare_image(image: Image.Image) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    crop_w, crop_h = max(int(w * 0.8), 1), max(int(h * 0.8), 1)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    cropped = rgb.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((128, 128), Image.Resampling.BILINEAR)


def _mobilenet_preprocess(image: Image.Image) -> np.ndarray:
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)


def extract_mobilenet_embedding(image: Image.Image) -> np.ndarray | None:
    session = _get_mobilenet_session()
    if session is None:
        return None
    tensor = _mobilenet_preprocess(image)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    raw = session.run([output_name], {input_name: tensor})[0][0].astype(np.float64)
    norm = float(np.linalg.norm(raw))
    return raw / max(norm, 1e-8)


def _extract_color_features_and_stats(image: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
    prepared = _prepare_image(image)
    rgb = np.asarray(prepared, dtype=np.float32) / 255.0
    hsv = np.asarray(prepared.convert("HSV"), dtype=np.float32) / 255.0

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    yellowness = float(np.mean((r + g) * 0.5 - b))
    red_green_diff = float(np.mean(r - g))
    blue_ratio = float(np.mean(b / (r + g + b + 1e-5)))

    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = np.sqrt(gx**2 + gy**2)

    features = np.array(
        [
            float(np.mean(r)),
            float(np.mean(g)),
            float(np.mean(b)),
            float(np.std(r)),
            float(np.std(g)),
            float(np.std(b)),
            float(np.mean(h_ch)),
            float(np.mean(s_ch)),
            float(np.mean(v_ch)),
            float(np.std(h_ch)),
            float(np.std(s_ch)),
            float(np.std(v_ch)),
            float(np.percentile(lum, 10)),
            float(np.percentile(lum, 50)),
            float(np.percentile(lum, 90)),
            yellowness,
            red_green_diff,
            blue_ratio,
            float(np.mean(grad)),
            float(np.std(grad)),
        ],
        dtype=np.float64,
    )

    stats: dict[str, float] = {
        "brightness": round(float(np.mean(lum)), 4),
        "saturation": round(float(np.mean(s_ch)), 4),
        "yellowness": round(yellowness, 4),
        "blueRatio": round(blue_ratio, 4),
        "sharpness": round(float(np.mean(grad)), 4),
    }

    return features, stats


def augment_water_image(image: Image.Image) -> list[Image.Image]:
    """Hasilkan variasi augmentasi deterministik untuk split training gambar air."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    crop_w, crop_h = max(int(w * 0.85), 1), max(int(h * 0.85), 1)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    center_zoom = rgb.crop((left, top, left + crop_w, top + crop_h))

    return [
        rgb,
        ImageOps.mirror(rgb),
        ImageOps.flip(rgb),
        center_zoom,
        ImageEnhance.Brightness(rgb).enhance(0.92),
        ImageEnhance.Brightness(rgb).enhance(1.08),
    ]


def extract_image_features_and_stats(
    image: Image.Image,
    use_mobilenet: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    color_features, stats = _extract_color_features_and_stats(image)
    if use_mobilenet:
        emb = extract_mobilenet_embedding(image)
        if emb is not None:
            return np.concatenate([emb, color_features]), stats
    return color_features, stats


def extract_from_path(path: Path, use_mobilenet: bool = True) -> np.ndarray:
    with Image.open(path) as img:
        vec, _ = extract_image_features_and_stats(img, use_mobilenet=use_mobilenet)
        return vec


def extract_from_bytes(raw: bytes, use_mobilenet: bool = True) -> tuple[np.ndarray, dict[str, float]]:
    with Image.open(io.BytesIO(raw)) as img:
        return extract_image_features_and_stats(img, use_mobilenet=use_mobilenet)
