"""Ekstraksi fitur visual dari gambar air untuk klasifikasi Clean vs Dirty."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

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


def _prepare_image(image: Image.Image) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    crop_w, crop_h = max(int(w * 0.8), 1), max(int(h * 0.8), 1)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    cropped = rgb.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((128, 128), Image.Resampling.BILINEAR)


def extract_image_features_and_stats(image: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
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

    stats: dict[str, Any] = {
        "brightness": round(float(np.mean(lum)), 4),
        "saturation": round(float(np.mean(s_ch)), 4),
        "yellowness": round(yellowness, 4),
        "blueRatio": round(blue_ratio, 4),
        "sharpness": round(float(np.mean(grad)), 4),
    }

    return features, stats


def extract_from_path(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        vec, _ = extract_image_features_and_stats(img)
        return vec


def extract_from_bytes(raw: bytes) -> tuple[np.ndarray, dict[str, float]]:
    with Image.open(io.BytesIO(raw)) as img:
        return extract_image_features_and_stats(img)
