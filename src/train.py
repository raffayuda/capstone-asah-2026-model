"""Pipeline training dan evaluasi model klasifikasi pesan pelanggan.

Skrip ini:
1. Membaca dataset berlabel (`data/raw/dataset.csv`).
2. Membersihkan data (hapus kosong/duplikat) dan menormalisasi teks.
3. Membagi train/test secara stratified dengan random seed tetap.
4. Melatih dan membandingkan beberapa model/konfigurasi dengan metrik sama.
5. Memilih model terbaik, menyimpannya (joblib) beserta metadata & laporan.

Jalankan dari root project:

    python -m src.train

Model tidak dilatih ulang saat API menerima request; artefak cukup dibuat
sekali (atau setiap dataset diperbarui).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.depot_models import train_depot_models
from src.preprocessing import normalize_text


def build_candidates() -> dict[str, Pipeline]:
    """Definisikan model/konfigurasi yang akan dibandingkan.

    Semua kandidat memakai `TfidfVectorizer` agar perbandingan setara. Kandidat
    harus mendukung `predict_proba` karena layanan membutuhkan confidence score.
    """

    return {
        # Kandidat utama gabungan n-gram kata (1-2) dan karakter (3-5): tahan typo/singkatan chat WA/TG.
        "tfidf_word_char_logreg": Pipeline(
            steps=[
                (
                    "tfidf",
                    FeatureUnion(
                        transformer_list=[
                            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
                ),
            ]
        ),
        # Pembanding kata (word n-gram).
        "tfidf_word12_logreg": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
                ),
            ]
        ),
        # Konfigurasi alternatif: fitur karakter, tahan typo/singkatan.
        "tfidf_char35_logreg": Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
                ),
            ]
        ),
        # Pembanding klasik untuk teks: Multinomial Naive Bayes.
        "tfidf_word12_nb": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", MultinomialNB(alpha=0.3)),
            ]
        ),
        # Logistic Regression dengan kalibrasi probabilitas (sigmoid + CV).
        # Tujuan: confidence lebih dekat ke peluang benar, sehingga ambang
        # needs_clarification lebih dapat dipercaya.
        "tfidf_word12_logreg_calibrated": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
        # Pembanding margin-based; dikalibrasi agar tetap menghasilkan probabilitas.
        "tfidf_word12_svc": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", CalibratedClassifierCV(LinearSVC(C=1.0), cv=3)),
            ]
        ),
    }


def load_dataset(path) -> pd.DataFrame:
    """Muat dan validasi dataset berlabel."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. Siapkan file CSV dengan kolom 'text' dan 'label'."
        )

    frame = pd.read_csv(path)
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset {path} tidak memiliki kolom: {sorted(missing)}")

    frame = frame[["text", "label"]].copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()

    before = len(frame)
    frame = frame[(frame["text"] != "") & (frame["text"].str.lower() != "nan")]
    frame = frame.drop_duplicates(subset=["text"])
    frame = frame.drop_duplicates(subset=["text", "label"])
    # Deduplikasi menurut bentuk ternormalisasi agar variasi yang hampir sama
    # tidak membuat evaluasi terlihat lebih baik dari kenyataan.
    frame["text_normalized"] = frame["text"].map(normalize_text)
    frame = frame[frame["text_normalized"] != ""]
    frame = frame.drop_duplicates(subset=["text_normalized"])

    removed = before - len(frame)
    if removed:
        print(f"[data] {removed} baris duplikat/kosong dibuang. Sisa {len(frame)} baris.")

    unknown = sorted(set(frame["label"]) - set(config.LABELS))
    if unknown:
        raise ValueError(f"Label tidak dikenal: {unknown}. Label valid: {config.LABELS}")

    return frame.reset_index(drop=True)


def summarize_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["label"].value_counts().to_dict()
    return {label: int(counts.get(label, 0)) for label in config.LABELS}


def multiclass_brier(y_true, probabilities, labels) -> float:
    """Brier score multiclass (rata-rata kuadrat selisih probabilitas vs one-hot).

    Semakin kecil semakin baik. Dipakai untuk menilai kualitas kalibrasi
    confidence, bukan hanya akurasi label.
    """

    index = {label: position for position, label in enumerate(labels)}
    one_hot = np.zeros_like(probabilities, dtype=float)
    for row, label in enumerate(y_true):
        one_hot[row, index[label]] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def evaluate_model(
    pipeline: Pipeline,
    x_test: pd.Series,
    y_test: pd.Series,
    labels: list[str],
) -> dict:
    y_pred = pipeline.predict(x_test)
    y_proba = pipeline.predict_proba(x_test)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "brier": multiclass_brier(list(y_test), y_proba, labels),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def analyze_thresholds(
    y_true,
    y_pred,
    y_proba,
    thresholds=(0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
) -> list[dict]:
    """Petakan trade-off ambang confidence: cakupan vs akurasi.

    `coverage`      : porsi pesan yang lolos ambang (diteruskan ke tahap berikutnya).
    `accuracy_covered`: akurasi pada pesan yang lolos.
    `accuracy_clarified`: akurasi jika pesan di bawah ambang TIDAK diproses
                          (dianggap minta klarifikasi).
    """

    y_true = np.asarray(y_true)
    confidence = y_proba.max(axis=1)
    correct = y_pred == y_true

    rows = []
    for threshold in thresholds:
        covered = confidence >= threshold
        count = int(covered.sum())
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(count / len(y_true)) if len(y_true) else 0.0,
                "accuracy_covered": float(correct[covered].mean()) if count else None,
                "accuracy_clarified": float(correct[~covered].mean()) if (~covered).any() else None,
                "clarified_count": int((~covered).sum()),
            }
        )
    return rows


def suggest_threshold(rows: list[dict], min_coverage: float = 0.6) -> float | None:
    """Saran ambang: akurasi tertinggi pada data yang lolos dengan cakupan wajar.

    Heuristik ini hanya alat bantu; keputusan akhir tetap bergantung kebutuhan
    bisnis (seberapa sering boleh meminta klarifikasi).
    """

    candidates = [row for row in rows if row["coverage"] >= min_coverage and row["accuracy_covered"]]
    if not candidates:
        return None
    return max(candidates, key=lambda row: row["accuracy_covered"])["threshold"]


def pick_best(comparison: dict[str, dict]) -> str:
    """Pilih model terbaik berdasarkan gabungan seimbang CV Macro-F1 dan Test Macro-F1."""

    def sort_key(name: str):
        metrics = comparison[name]
        cv_f1 = metrics.get("cv_macro_f1", metrics["macro_f1"])
        balanced = (cv_f1 + metrics["macro_f1"]) / 2.0
        prefer_primary = 0 if name == "tfidf_word_char_logreg" else 1
        return (
            -round(balanced, 6),
            -metrics["macro_f1"],
            prefer_primary,
            -metrics["accuracy"],
            name,
        )

    return sorted(comparison.keys(), key=sort_key)[0]


def save_confusion_matrix_png(matrix, labels, path) -> bool:
    """Simpan confusion matrix sebagai PNG. Kembalikan False bila matplotlib absen."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - hanya bila matplotlib tidak ada
        print(f"[warn] Matplotlib tidak tersedia ({exc}); lewati confusion_matrix.png")
        return False

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title("Confusion Matrix - Data Test")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                str(matrix[i][j]),
                ha="center",
                va="center",
                color="black" if matrix[i][j] < max(max(row) for row in matrix) * 0.6 else "white",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    config.ensure_dirs()

    print(f"[*] Memuat dataset: {config.TRAIN_DATASET_PATH}")
    frame = load_dataset(config.TRAIN_DATASET_PATH)
    counts = summarize_counts(frame)
    print(f"[data] Jumlah per kelas: {counts}")

    x = frame["text_normalized"]
    y = frame["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    print(f"[data] Train: {len(x_train)} | Test: {len(x_test)}")

    # Simpan hasil pembagian untuk audit/reproduksi.
    train_frame = (
        pd.DataFrame({"text": frame.loc[x_train.index, "text"], "label": y_train})
        .reset_index(drop=True)
    )
    test_frame = (
        pd.DataFrame({"text": frame.loc[x_test.index, "text"], "label": y_test})
        .reset_index(drop=True)
    )
    train_frame.to_csv(config.PROCESSED_DATA_DIR / "train.csv", index=False)
    test_frame.to_csv(config.PROCESSED_DATA_DIR / "test.csv", index=False)

    labels = config.LABELS
    candidates = build_candidates()
    comparison: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    for name, pipeline in candidates.items():
        print(f"[train] Melatih {name} ...")
        cv_macro_f1 = float(
            cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="f1_macro").mean()
        )
        pipeline.fit(x_train, y_train)
        fitted[name] = pipeline
        result = evaluate_model(pipeline, x_test, y_test, labels)
        comparison[name] = {
            "cv_macro_f1": cv_macro_f1,
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "weighted_f1": result["weighted_f1"],
            "brier": result["brier"],
            "per_class": result["per_class"],
            "confusion_matrix": result["confusion_matrix"],
        }

    best_name = pick_best(comparison)
    best_pipeline = fitted[best_name]
    best_result = evaluate_model(best_pipeline, x_test, y_test, labels)
    print(f"[train] Model terpilih: {best_name} (macro F1={best_result['macro_f1']:.4f})")

    # --- Analisis ambang confidence ---
    threshold_rows = analyze_thresholds(y_test, best_result["y_pred"], best_result["y_proba"])
    suggested_threshold = suggest_threshold(threshold_rows)

    # --- Laporan teks ---
    report_text = classification_report(y_test, best_result["y_pred"], labels=labels, zero_division=0)
    header = (
        f"Laporan klasifikasi pesan pelanggan\n"
        f"Model terpilih : {best_name}\n"
        f"Versi model    : {config.MODEL_VERSION}\n"
        f"Waktu          : {datetime.now(timezone.utc).isoformat()}\n"
        f"Data test      : {len(x_test)} baris (stratified {int((1 - config.TEST_SIZE) * 100)}:"
        f"{int(config.TEST_SIZE * 100)}, seed={config.RANDOM_SEED})\n"
        f"Macro F1       : {best_result['macro_f1']:.4f}\n"
        f"Accuracy       : {best_result['accuracy']:.4f}\n"
        f"Brier (kalibrasi, makin kecil makin baik): {best_result['brier']:.4f}\n"
        f"Ambang aktif   : {config.CONFIDENCE_THRESHOLD} "
        f"(saran dari data test: {suggested_threshold})\n"
        f"{'-' * 60}\n"
    )
    config.REPORT_TEXT_PATH.write_text(header + report_text, encoding="utf-8")

    metrics = {
        "model_version": config.MODEL_VERSION,
        "selected_model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(config.TRAIN_DATASET_PATH.relative_to(config.PROJECT_ROOT)),
            "total_rows": int(len(frame)),
            "per_class": counts,
            "is_synthetic": True,
        },
        "split": {
            "test_size": config.TEST_SIZE,
            "random_seed": config.RANDOM_SEED,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        },
        "test_metrics": {
            "accuracy": best_result["accuracy"],
            "macro_f1": best_result["macro_f1"],
            "weighted_f1": best_result["weighted_f1"],
            "brier": best_result["brier"],
            "per_class": best_result["per_class"],
            "confusion_matrix": best_result["confusion_matrix"],
        },
        "threshold_analysis": {
            "active_threshold": config.CONFIDENCE_THRESHOLD,
            "suggested_threshold": suggested_threshold,
            "note": (
                "Saran ambang adalah heuristik (akurasi tertinggi pada cakupan >= 0.6). "
                "Confidence tetap belum tentu sama dengan peluang benar yang terkalibrasi."
            ),
            "rows": threshold_rows,
        },
        "labels": labels,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
    }

    comparison_payload = {
        "note": (
            "Semua kandidat memakai TF-IDF dan dievaluasi pada split test yang sama "
            "(stratified, seed tetap). Model terpilih adalah macro F1 tertinggi. "
            "Brier mengukur kualitas kalibrasi confidence (makin kecil makin baik)."
        ),
        "selected_model": best_name,
        "candidates": {
            name: {
                "cv_macro_f1": round(payload.get("cv_macro_f1", payload["macro_f1"]), 4),
                "accuracy": round(payload["accuracy"], 4),
                "macro_f1": round(payload["macro_f1"], 4),
                "weighted_f1": round(payload["weighted_f1"], 4),
                "brier": round(payload["brier"], 4),
            }
            for name, payload in comparison.items()
        },
    }

    # --- Dataset holdout tambahan (variasi baru) ---
    if config.HOLDOUT_DATASET_PATH.exists():
        holdout = load_dataset(config.HOLDOUT_DATASET_PATH)
        x_holdout = holdout["text"].map(normalize_text)
        y_holdout = holdout["label"]
        holdout_pred = best_pipeline.predict(x_holdout)
        holdout_report = classification_report(
            y_holdout, holdout_pred, labels=labels, zero_division=0
        )
        holdout_macro = float(f1_score(y_holdout, holdout_pred, average="macro", zero_division=0))
        metrics["holdout_metrics"] = {
            "rows": int(len(holdout)),
            "macro_f1": holdout_macro,
            "accuracy": float(accuracy_score(y_holdout, holdout_pred)),
            "report": holdout_report,
        }
        config.HOLDOUT_REPORT_PATH.write_text(
            f"Evaluasi dataset holdout (variasi baru, tidak dipakai training)\n"
            f"Model: {best_name} | Macro F1: {holdout_macro:.4f}\n"
            f"{'-' * 60}\n" + holdout_report,
            encoding="utf-8",
        )
        print(f"[eval] Holdout macro F1: {holdout_macro:.4f} ({len(holdout)} baris)")

    # --- Simpan artefak ---
    joblib.dump(best_pipeline, config.MODEL_PATH)
    config.METADATA_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    config.METRICS_PATH.write_text(
        json.dumps(
            {
                "model_version": config.MODEL_VERSION,
                "selected_model": best_name,
                "test_metrics": metrics["test_metrics"],
                "holdout_metrics": metrics.get("holdout_metrics", {}),
                "threshold_analysis": {
                    "active_threshold": config.CONFIDENCE_THRESHOLD,
                    "suggested_threshold": suggested_threshold,
                    "rows": threshold_rows,
                },
                "labels": labels,
                "confidence_threshold": config.CONFIDENCE_THRESHOLD,
                "dataset_summary": {
                    "total_rows": len(frame),
                    "per_class": counts,
                    "is_synthetic": True,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    config.COMPARISON_PATH.write_text(
        json.dumps(comparison_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    config.THRESHOLD_ANALYSIS_PATH.write_text(
        json.dumps(
            {
                "model": best_name,
                "active_threshold": config.CONFIDENCE_THRESHOLD,
                "suggested_threshold": suggested_threshold,
                "note": metrics["threshold_analysis"]["note"],
                "rows": threshold_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    save_confusion_matrix_png(best_result["confusion_matrix"], labels, config.CONFUSION_MATRIX_PATH)

    print("\n=== Ringkasan perbandingan model (data test) ===")
    for name, payload in comparison.items():
        marker = " <== terpilih" if name == best_name else ""
        print(
            f"  - {name}: macro F1={payload['macro_f1']:.4f} | acc={payload['accuracy']:.4f} "
            f"| brier={payload['brier']:.4f}{marker}"
        )
    print("\n=== Analisis ambang confidence (data test) ===")
    print("  ambang | cakupan | akurasi(lolos) | akurasi(perlu klarifikasi)")
    for row in threshold_rows:
        covered = f"{row['accuracy_covered']:.3f}" if row["accuracy_covered"] is not None else "  -  "
        clarified = (
            f"{row['accuracy_clarified']:.3f}" if row["accuracy_clarified"] is not None else "  -  "
        )
        print(f"   {row['threshold']:.2f}  |  {row['coverage']:.2f}   |     {covered}      |        {clarified}")
    print(f"  Saran ambang (cakupan >= 0.6): {suggested_threshold}")
    print(f"\n[ok] Model disimpan di {config.MODEL_PATH}")
    print(f"[ok] Metadata           {config.METADATA_PATH}")
    print(f"[ok] Metrik             {config.METRICS_PATH}")
    print(f"[ok] Perbandingan       {config.COMPARISON_PATH}")
    print(f"[ok] Analisis ambang    {config.THRESHOLD_ANALYSIS_PATH}")
    print(f"[ok] Laporan teks       {config.REPORT_TEXT_PATH}")
    train_depot_models()


if __name__ == "__main__":
    main()
