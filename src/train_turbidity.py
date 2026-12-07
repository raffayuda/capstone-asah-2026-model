"""Training model kekeruhan (turbidity) dari dataset WaTur.

Alur:
1. Baca manifest hasil ``python -m src.prepare_turbidity``.
2. Ekstrak fitur gambar (MobileNetV3 ONNX + statistik warna) dan cache ke .npz.
3. Latih dua kepala dari fitur yang sama:
   - regresi NTU (estimasi angka),
   - klasifikasi biner <=5 NTU (CLEAN) vs >5 NTU (DIRTY).
4. Evaluasi pada split val/test (Formazine) dan test eksternal
   (Kaolin = turbidan berbeda, Clear Plastic = wadah berbeda).
5. Simpan artefak ``models/water_turbidity.joblib`` + laporan JSON.

Jalankan dari root project (butuh dependensi repo: scikit-learn, onnxruntime):

    python -m src.prepare_turbidity --data-dir data/raw/watur
    python -m src.train_turbidity

Uji cepat tanpa MobileNet (hanya 20 fitur warna, beberapa detik):

    python -m src.train_turbidity --features color --sample-per-level 60 --no-cache
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import extract_from_path

BINARY_THRESHOLD_NTU = 5.0
JERNIH_MAX_NTU = 2.5

DEFAULT_MANIFEST = config.PROCESSED_DATA_DIR / "turbidity_manifest.csv"
DEFAULT_MODEL = config.MODELS_DIR / "water_turbidity.joblib"
DEFAULT_REPORT = config.REPORTS_DIR / "turbidity_metrics.json"


# --- Fitur -----------------------------------------------------------------
def extract_feature_matrix(
    frame: pd.DataFrame,
    *,
    use_mobilenet: bool,
    cache_path: Path | None,
    rebuild: bool,
    sample_per_level: int | None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Ekstrak fitur untuk setiap baris manifest, dengan cache opsional."""

    if cache_path is not None and cache_path.exists() and not rebuild:
        cached = np.load(cache_path, allow_pickle=True)
        cached_paths = cached["paths"] if "paths" in cached else np.array([])
        if len(cached_paths) == len(frame) and np.array_equal(cached_paths, frame["path"].to_numpy()):
            print(f"[fitur] Memakai cache {cache_path}")
            return cached["X"].astype(np.float32), frame
        print("[fitur] Cache tidak cocok dengan manifest; ekstraksi ulang.")

    if sample_per_level:
        # Ambil sampel merata per (dataset, level) untuk uji cepat.
        parts = [
            part.sample(min(len(part), sample_per_level), random_state=config.RANDOM_SEED)
            for _, part in frame.groupby(["dataset", "level"])
        ]
        frame = pd.concat(parts).reset_index(drop=True)
        print(f"[fitur] Mode sampel: {len(frame)} gambar")

    vectors: list[np.ndarray] = []
    kept_rows: list[int] = []
    failed = 0
    started = time.time()

    for position, row in enumerate(frame.itertuples(index=False)):
        try:
            vector = extract_from_path(Path(row.path), use_mobilenet=use_mobilenet)
        except Exception as exc:  # gambar rusak / tidak terbaca
            failed += 1
            if failed <= 5:
                print(f"[warn] Gagal membaca {row.path}: {exc}")
            continue
        vectors.append(vector)
        kept_rows.append(position)
        if (len(vectors) % 500) == 0:
            elapsed = time.time() - started
            rate = len(vectors) / max(elapsed, 1e-6)
            print(f"[fitur] {len(vectors)} gambar ({rate:.1f}/detik)")

    if failed:
        print(f"[warn] {failed} gambar dilewati karena gagal dibaca.")

    features = np.vstack(vectors).astype(np.float32)
    kept = frame.iloc[kept_rows].reset_index(drop=True)

    if cache_path is not None and not sample_per_level:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=features, paths=kept["path"].to_numpy())
        print(f"[fitur] Cache disimpan di {cache_path}")

    return features, kept


# --- Metrik ----------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    spearman = float(spearmanr(y_true, y_pred).statistic)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "spearman": round(spearman, 4),
    }


def binary_metrics(y_true_ntu: np.ndarray, pred_dirty: np.ndarray, dirty_prob: np.ndarray | None = None) -> dict:
    true_dirty = (y_true_ntu > BINARY_THRESHOLD_NTU).astype(int)
    pred_dirty = pred_dirty.astype(int)

    matrix = confusion_matrix(true_dirty, pred_dirty, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    payload = {
        "accuracy": round(float(accuracy_score(true_dirty, pred_dirty)), 4),
        "macro_f1": round(float(f1_score(true_dirty, pred_dirty, average="macro", zero_division=0)), 4),
        "dirty_precision": round(
            float(true_positive / max(true_positive + false_positive, 1)), 4
        ),
        "dirty_recall": round(float(true_positive / max(true_positive + false_negative, 1)), 4),
        "false_clean_rate": round(
            float(false_negative / max(false_negative + true_positive, 1)), 4
        ),
        "confusion_matrix": matrix.tolist(),
        "n": int(len(true_dirty)),
    }
    if dirty_prob is not None and len(np.unique(true_dirty)) == 2:
        payload["roc_auc"] = round(float(roc_auc_score(true_dirty, dirty_prob)), 4)
    return payload


def three_class_metrics(y_true_ntu: np.ndarray, y_pred_ntu: np.ndarray) -> dict:
    def bucket(values: np.ndarray) -> np.ndarray:
        return np.where(values <= JERNIH_MAX_NTU, 0, np.where(values <= BINARY_THRESHOLD_NTU, 1, 2))

    true_bucket = bucket(y_true_ntu)
    pred_bucket = bucket(y_pred_ntu)
    return {
        "accuracy": round(float(accuracy_score(true_bucket, pred_bucket)), 4),
        "macro_f1": round(float(f1_score(true_bucket, pred_bucket, average="macro", zero_division=0)), 4),
        "labels": ["jernih", "waspada", "keruh"],
        "confusion_matrix": confusion_matrix(true_bucket, pred_bucket, labels=[0, 1, 2]).tolist(),
        "n": int(len(true_bucket)),
    }


# --- Training --------------------------------------------------------------
def build_regressors() -> dict[str, object]:
    # RandomForest sengaja tidak dipakai: pada 596 dimensi ia butuh ~9 menit
    # dan val MAE-nya lebih buruk daripada HistGradientBoosting.
    return {
        "ridge": Ridge(alpha=1.0),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=config.RANDOM_SEED
        ),
    }


def build_classifiers() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=3000, C=1.0, class_weight="balanced", n_jobs=-1, random_state=config.RANDOM_SEED
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=config.RANDOM_SEED
        ),
    }


def fit_and_select_regressor(x_train, y_train, x_val, y_val):
    comparison = {}
    fitted = {}
    for name, estimator in build_regressors().items():
        print(f"[train] Regressor {name} ...")
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        pipe.fit(x_train, y_train)
        metrics = regression_metrics(y_val, pipe.predict(x_val))
        comparison[name] = metrics
        fitted[name] = pipe
        print(f"        val MAE={metrics['mae']} | R2={metrics['r2']} | Spearman={metrics['spearman']}")
    best = min(comparison, key=lambda name: comparison[name]["mae"])
    return best, fitted[best], comparison


def fit_and_select_classifier(x_train, y_train, x_val, y_val):
    comparison = {}
    fitted = {}
    for name, estimator in build_classifiers().items():
        print(f"[train] Classifier {name} ...")
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        pipe.fit(x_train, y_train)
        probs = pipe.predict_proba(x_val)[:, 1]
        preds = (probs >= 0.5).astype(int)
        metrics = {
            "accuracy": round(float(accuracy_score(y_val, preds)), 4),
            "macro_f1": round(float(f1_score(y_val, preds, average="macro", zero_division=0)), 4),
        }
        if len(np.unique(y_val)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_val, probs)), 4)
        comparison[name] = metrics
        fitted[name] = pipe
        print(f"        val acc={metrics['accuracy']} | macroF1={metrics['macro_f1']}")
    best = max(comparison, key=lambda name: (comparison[name]["macro_f1"], comparison[name]["accuracy"]))
    return best, fitted[best], comparison


def evaluate_split(name, x, frame, regressor, classifier) -> dict:
    y_ntu = frame["ntu"].to_numpy(dtype=float)
    pred_ntu = regressor.predict(x)
    dirty_prob = classifier.predict_proba(x)[:, 1]
    return {
        "rows": int(len(frame)),
        "regression": regression_metrics(y_ntu, pred_ntu),
        "binary_from_regression": binary_metrics(y_ntu, pred_ntu > BINARY_THRESHOLD_NTU),
        "binary_from_classifier": binary_metrics(y_ntu, dirty_prob >= 0.5, dirty_prob),
        "three_class": three_class_metrics(y_ntu, pred_ntu),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih model kekeruhan WaTur.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out-report", default=str(DEFAULT_REPORT))
    parser.add_argument(
        "--features",
        choices=["both", "mobilenet", "color"],
        default="both",
        help="'both' = MobileNet + warna (default), 'color' = 20 fitur warna saja.",
    )
    parser.add_argument("--sample-per-level", type=int, default=None, help="Batasi gambar per level (uji cepat).")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config.ensure_dirs()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest tidak ditemukan: {manifest_path}. Jalankan dulu: "
            "python -m src.prepare_turbidity --data-dir data/raw/watur"
        )

    frame = pd.read_csv(manifest_path)
    frame["ntu"] = frame["ntu"].astype(float)
    print(f"[data] {len(frame)} baris dari {manifest_path}")

    use_mobilenet = args.features in {"both", "mobilenet"}
    cache_path = None
    if not args.no_cache:
        cache_path = config.PROCESSED_DATA_DIR / f"turbidity_features_{args.features}.npz"

    x, frame = extract_feature_matrix(
        frame,
        use_mobilenet=use_mobilenet,
        cache_path=cache_path,
        rebuild=args.rebuild_cache,
        sample_per_level=args.sample_per_level,
    )
    print(f"[fitur] Dimensi: {x.shape}")

    train_mask = (frame["split"] == "train").to_numpy()
    val_mask = (frame["split"] == "val").to_numpy()
    test_mask = (frame["split"] == "test").to_numpy()

    if train_mask.sum() == 0 or val_mask.sum() == 0:
        raise ValueError("Manifest harus punya split 'train' dan 'val'.")

    y_binary = (frame["ntu"] > BINARY_THRESHOLD_NTU).astype(int).to_numpy()

    reg_name, regressor, reg_comparison = fit_and_select_regressor(
        x[train_mask], frame.loc[train_mask, "ntu"].to_numpy(float), x[val_mask], frame.loc[val_mask, "ntu"].to_numpy(float)
    )
    clf_name, classifier, clf_comparison = fit_and_select_classifier(
        x[train_mask], y_binary[train_mask], x[val_mask], y_binary[val_mask]
    )

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "features": {
            "mode": args.features,
            "use_mobilenet": use_mobilenet,
            "dim": int(x.shape[1]),
        },
        "rows": {
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "selected": {"regressor": reg_name, "classifier": clf_name},
        "val_comparison": {"regressors": reg_comparison, "classifiers": clf_comparison},
        "threshold_ntu": BINARY_THRESHOLD_NTU,
    }

    report["test"] = evaluate_split("test", x[test_mask], frame.loc[test_mask], regressor, classifier)
    test_block = report["test"]
    print(
        f"\n[test] regresi MAE={test_block['regression']['mae']} NTU | "
        f"classifier acc={test_block['binary_from_classifier']['accuracy']} "
        f"F1={test_block['binary_from_classifier']['macro_f1']} "
        f"false_clean={test_block['binary_from_classifier']['false_clean_rate']}"
    )

    report["test_by_dataset"] = {}
    for dataset in sorted(frame.loc[test_mask, "dataset"].unique()):
        mask = test_mask & (frame["dataset"] == dataset).to_numpy()
        if mask.sum() == 0:
            continue
        report["test_by_dataset"][dataset] = evaluate_split(
            dataset, x[mask], frame.loc[mask], regressor, classifier
        )
        block = report["test_by_dataset"][dataset]
        print(
            f"[test:{dataset}] regresi MAE={block['regression']['mae']} NTU | "
            f"classifier acc={block['binary_from_classifier']['accuracy']} "
            f"F1={block['binary_from_classifier']['macro_f1']} "
            f"false_clean={block['binary_from_classifier']['false_clean_rate']}"
        )

    external_mask = (frame["split"] == "external").to_numpy()
    report["external"] = {}
    for dataset in sorted(frame.loc[external_mask, "dataset"].unique()):
        mask = external_mask & (frame["dataset"] == dataset).to_numpy()
        if mask.sum() == 0:
            continue
        report["external"][dataset] = evaluate_split(dataset, x[mask], frame.loc[mask], regressor, classifier)
        block = report["external"][dataset]
        print(
            f"[external:{dataset}] regresi MAE={block['regression']['mae']} NTU | "
            f"classifier acc={block['binary_from_classifier']['accuracy']} "
            f"false_clean={block['binary_from_classifier']['false_clean_rate']}"
        )

    artifact = {
        "pipeline_reg": regressor,
        "pipeline_clf": classifier,
        "selected_model_reg": reg_name,
        "selected_model_clf": clf_name,
        "features": report["features"],
        "backbone": "mobilenet_v3_small+color" if args.features == "both" else (
            "mobilenet_v3_small" if args.features == "mobilenet" else "color_stats_only"
        ),
        "use_mobilenet": use_mobilenet,
        "feature_dim": int(x.shape[1]),
        "threshold_ntu": BINARY_THRESHOLD_NTU,
        "jernih_max_ntu": JERNIH_MAX_NTU,
        "labels_binary": ["clean", "dirty"],
        "labels_3": ["jernih", "waspada", "keruh"],
        "metrics": report,
    }

    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_model)

    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[ok] Model  : {out_model}")
    print(f"[ok] Laporan: {out_report}")


if __name__ == "__main__":
    main()
