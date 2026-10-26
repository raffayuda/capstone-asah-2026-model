"""Skrip evaluasi mandiri untuk model yang sudah dilatih.

Berguna untuk memeriksa ulang artefak model tanpa melatih dari awal, misal
setelah menyiapkan dataset evaluasi baru:

    python -m src.evaluate --dataset data/raw/dataset_holdout.csv
    python -m src.evaluate --dataset data/processed/test.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src import config
from src.preprocessing import normalize_text


def evaluate(dataset_path, model_path) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan di {model_path}. Latih dulu dengan: python -m src.train"
        )

    pipeline = joblib.load(model_path)
    frame = pd.read_csv(dataset_path)
    if "label" not in frame.columns or "text" not in frame.columns:
        raise ValueError("Dataset evaluasi harus memiliki kolom 'text' dan 'label'.")

    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text_normalized"] = frame["text"].astype(str).map(normalize_text)
    frame = frame[frame["text_normalized"] != ""]

    y_true = frame["label"]
    y_pred = pipeline.predict(frame["text_normalized"])
    labels = config.LABELS

    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    print(f"Dataset   : {dataset_path} ({len(frame)} baris)")
    print(f"Macro F1  : {macro_f1:.4f}\n")
    print(report)
    print("Confusion matrix (baris=aktual, kolom=prediksi):")
    print(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels))

    return {
        "dataset": str(dataset_path),
        "rows": int(len(frame)),
        "macro_f1": macro_f1,
        "report": report,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluasi model klasifikasi pesan.")
    parser.add_argument(
        "--dataset",
        default=str(config.HOLDOUT_DATASET_PATH),
        help="Path CSV berlabel dengan kolom text dan label.",
    )
    parser.add_argument(
        "--model",
        default=str(config.MODEL_PATH),
        help="Path artefak model joblib.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Opsional: simpan hasil evaluasi sebagai JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate(Path(args.dataset), Path(args.model))
    if args.out:
        Path(args.out).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n[ok] Hasil evaluasi disimpan di {args.out}")


if __name__ == "__main__":
    main()
