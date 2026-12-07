"""Training pipeline untuk model operasional depot:
1. Delivery ETA Regression (Food_Delivery_Times.csv)
2. Water Potability Tabular Classification (water_potability.csv)
3. Water Visual Cleanliness Classification (water-images)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src import config
from src.features import (
    augment_water_image,
    extract_image_features_and_stats,
    has_mobilenet_backbone,
)

DELIVERY_NUM_COLS = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
DELIVERY_CAT_COLS = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
WATER_TABULAR_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def train_delivery_model() -> dict:
    df = pd.read_csv(config.DELIVERY_DATASET_PATH)
    feature_cols = DELIVERY_NUM_COLS + DELIVERY_CAT_COLS
    X = df[feature_cols]
    y = df["Delivery_Time_min"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_SEED
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                DELIVERY_NUM_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                DELIVERY_CAT_COLS,
            ),
        ]
    )

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=config.RANDOM_SEED
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=3, random_state=config.RANDOM_SEED
        ),
    }

    best_name = None
    best_metrics = None
    comparison = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        comparison[name] = {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 4)}
        if best_metrics is None or mae < best_metrics["mae"]:
            best_name = name
            best_metrics = comparison[name]

    final_pipeline = Pipeline([("prep", preprocessor), ("model", candidates[best_name])])
    final_pipeline.fit(X, y)

    artifact = {
        "pipeline": final_pipeline,
        "selected_model": best_name,
        "feature_cols": feature_cols,
        "metrics": best_metrics,
        "comparison": comparison,
        "rows": len(df),
    }
    joblib.dump(artifact, config.DELIVERY_MODEL_PATH)
    return {
        "selected_model": best_name,
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_metrics": best_metrics,
        "comparison": comparison,
    }


def train_water_tabular_model() -> dict:
    df = pd.read_csv(config.WATER_TABULAR_DATASET_PATH)
    X = df[WATER_TABULAR_COLS]
    y = df["Potability"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_SEED
    )

    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=240, max_depth=12, min_samples_leaf=3, random_state=config.RANDOM_SEED
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=240, max_depth=14, min_samples_leaf=3, random_state=config.RANDOM_SEED
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=config.RANDOM_SEED
        ),
    }

    best_name = None
    best_metrics = None
    comparison = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro"))
        roc_auc = float(roc_auc_score(y_test, probs))
        comparison[name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "roc_auc": round(roc_auc, 4),
        }
        if best_metrics is None or roc_auc > best_metrics["roc_auc"]:
            best_name = name
            best_metrics = comparison[name]

    final_pipeline = Pipeline([("prep", prep), ("model", candidates[best_name])])
    final_pipeline.fit(X, y)

    medians = {col: round(float(df[col].median()), 4) for col in WATER_TABULAR_COLS}
    artifact = {
        "pipeline": final_pipeline,
        "selected_model": best_name,
        "feature_cols": WATER_TABULAR_COLS,
        "medians": medians,
        "metrics": best_metrics,
        "comparison": comparison,
        "rows": len(df),
    }
    joblib.dump(artifact, config.WATER_TABULAR_MODEL_PATH)
    return {
        "selected_model": best_name,
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "medians": medians,
        "test_metrics": best_metrics,
        "comparison": comparison,
    }


MOBILENET_EMBEDDING_DIM = 576


def _image_source_tag(file_path: Path) -> str:
    """Identifikasi sumber dataset (roboflow vs kaggle) berdasarkan prefiks nama berkas."""
    return "roboflow" if file_path.name.lower().startswith("rf_") else "kaggle"


def _load_image_split_with_meta(
    split_dir: Path,
    *,
    augment: bool = False,
    use_mobilenet: bool = True,
    source_filter: str = "all",
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Muat fitur gambar beserta metadata sumber dan penanda citra asli (non-augmentasi)."""
    if source_filter not in {"all", "kaggle", "roboflow"}:
        raise ValueError(f"Unsupported source_filter: {source_filter}")

    xs, ys, sources, is_orig = [], [], [], []
    raw_count = 0
    label_map = [("Clean-samples", 0), ("Dirty-samples", 1)]
    for folder, label in label_map:
        folder_path = split_dir / folder
        if not folder_path.exists():
            continue
        for file_path in sorted(folder_path.iterdir()):
            if not (file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            tag = _image_source_tag(file_path)
            if source_filter != "all" and tag != source_filter:
                continue
            raw_count += 1
            with Image.open(file_path) as img:
                views = augment_water_image(img) if augment else [img]
                for idx, view in enumerate(views):
                    vec, _ = extract_image_features_and_stats(view, use_mobilenet=use_mobilenet)
                    xs.append(vec)
                    ys.append(label)
                    sources.append(tag)
                    is_orig.append(idx == 0)

    if not xs:
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty((0,), dtype=int),
            0,
            np.empty((0,), dtype=object),
            np.empty((0,), dtype=bool),
        )
    return (
        np.array(xs, dtype=np.float64),
        np.array(ys, dtype=int),
        raw_count,
        np.array(sources, dtype=object),
        np.array(is_orig, dtype=bool),
    )


def _load_image_split(
    split_dir: Path,
    *,
    augment: bool = False,
    use_mobilenet: bool = True,
    source_filter: str = "all",
) -> tuple[np.ndarray, np.ndarray, int]:
    X, y, raw_count, _, _ = _load_image_split_with_meta(
        split_dir,
        augment=augment,
        use_mobilenet=use_mobilenet,
        source_filter=source_filter,
    )
    return X, y, raw_count


def _evaluate_binary_classifier(
    estimator_factory,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, float | int]:
    """Latih pipeline StandardScaler + classifier dan hitung akurasi, Macro-F1, serta ROC-AUC."""
    pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator_factory())])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_eval)
    probs = pipe.predict_proba(X_eval)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_eval, preds)), 4),
        "macro_f1": round(float(f1_score(y_eval, preds, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_eval, probs)), 4),
        "train_rows_aug": int(len(X_train)),
        "eval_rows": int(len(y_eval)),
    }


def _compute_similarity_audit(
    X_ref: np.ndarray,
    X_query: np.ndarray,
    *,
    emb_dim: int = MOBILENET_EMBEDDING_DIM,
    threshold: float = 0.95,
) -> dict[str, float | int] | None:
    """Audit kemiripan kosinus embedding test terhadap train untuk mendeteksi near-duplicate."""
    if len(X_ref) == 0 or len(X_query) == 0:
        return None
    use_dim = emb_dim if X_ref.shape[1] >= emb_dim else X_ref.shape[1]
    ref_vec = X_ref[:, :use_dim]
    query_vec = X_query[:, :use_dim]
    ref_norm = ref_vec / np.maximum(np.linalg.norm(ref_vec, axis=1, keepdims=True), 1e-12)
    query_norm = query_vec / np.maximum(np.linalg.norm(query_vec, axis=1, keepdims=True), 1e-12)
    max_sim = np.max(query_norm @ ref_norm.T, axis=1)
    return {
        "query_rows": int(len(X_query)),
        "ref_rows": int(len(X_ref)),
        "mean_max_cosine": round(float(np.mean(max_sim)), 4),
        "median_max_cosine": round(float(np.median(max_sim)), 4),
        "gt_095_count": int(np.sum(max_sim > threshold)),
        "gt_095_ratio": round(float(np.mean(max_sim > threshold)), 4),
    }


def train_water_image_model() -> dict:
    use_mobilenet = has_mobilenet_backbone()
    backbone = "mobilenet_v3_small+color" if use_mobilenet else "color_stats_only"

    X_train, y_train, train_raw_count, train_src, train_is_orig = _load_image_split_with_meta(
        config.WATER_IMAGES_DIR / "train", augment=True, use_mobilenet=use_mobilenet
    )
    X_test, y_test, test_raw_count, test_src, _ = _load_image_split_with_meta(
        config.WATER_IMAGES_DIR / "test", augment=False, use_mobilenet=use_mobilenet
    )

    candidate_factories = {
        "logistic_regression": lambda: LogisticRegression(
            max_iter=2000, C=0.3, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
        "svm_rbf": lambda: SVC(
            C=1.5, kernel="rbf", probability=True, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=250, max_depth=8, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
    }

    rf_tr_mask = train_src == "roboflow"
    kg_tr_mask = train_src == "kaggle"
    rf_orig_mask = train_is_orig & rf_tr_mask
    kg_orig_mask = train_is_orig & kg_tr_mask
    rf_te_mask = test_src == "roboflow"
    kg_te_mask = test_src == "kaggle"

    has_cross_eval = (
        np.any(rf_tr_mask)
        and np.any(kg_tr_mask)
        and np.any(rf_te_mask)
        and np.any(kg_te_mask)
        and len(np.unique(y_train[rf_tr_mask])) == 2
        and len(np.unique(y_train[kg_tr_mask])) == 2
    )

    if has_cross_eval:
        X_kg_all = np.vstack([X_train[kg_orig_mask], X_test[kg_te_mask]])
        y_kg_all = np.concatenate([y_train[kg_orig_mask], y_test[kg_te_mask]])
        X_rf_all = np.vstack([X_train[rf_orig_mask], X_test[rf_te_mask]])
        y_rf_all = np.concatenate([y_train[rf_orig_mask], y_test[rf_te_mask]])

    best_name = None
    best_score: tuple[float, float, float] | None = None
    comparison: dict[str, dict] = {}
    cross_comparison: dict[str, dict] = {}

    for name, factory in candidate_factories.items():
        internal = _evaluate_binary_classifier(factory, X_train, y_train, X_test, y_test)
        comparison[name] = {
            "accuracy": internal["accuracy"],
            "macro_f1": internal["macro_f1"],
            "roc_auc": internal["roc_auc"],
        }

        if has_cross_eval:
            rf_to_kg = _evaluate_binary_classifier(
                factory, X_train[rf_tr_mask], y_train[rf_tr_mask], X_kg_all, y_kg_all
            )
            kg_to_rf = _evaluate_binary_classifier(
                factory, X_train[kg_tr_mask], y_train[kg_tr_mask], X_rf_all, y_rf_all
            )
            cross_acc = round((rf_to_kg["accuracy"] + kg_to_rf["accuracy"]) / 2.0, 4)
            cross_f1 = round((rf_to_kg["macro_f1"] + kg_to_rf["macro_f1"]) / 2.0, 4)
            cross_auc = round((rf_to_kg["roc_auc"] + kg_to_rf["roc_auc"]) / 2.0, 4)
            cross_comparison[name] = {
                "rf_to_kaggle": rf_to_kg,
                "kaggle_to_rf": kg_to_rf,
                "mean_accuracy": cross_acc,
                "mean_macro_f1": cross_f1,
                "mean_roc_auc": cross_auc,
            }
            comparison[name]["cross_accuracy"] = cross_acc
            comparison[name]["cross_macro_f1"] = cross_f1
            comparison[name]["cross_roc_auc"] = cross_auc
            score = (cross_f1, cross_auc, float(internal["macro_f1"]))
        else:
            score = (
                float(internal["macro_f1"]),
                float(internal["roc_auc"]),
                float(internal["accuracy"]),
            )

        if best_score is None or score > best_score:
            best_score = score
            best_name = name

    selection_criterion = (
        "cross_dataset_mean_macro_f1" if has_cross_eval else "internal_test_macro_f1"
    )
    best_metrics = {
        "accuracy": comparison[best_name]["accuracy"],
        "macro_f1": comparison[best_name]["macro_f1"],
        "roc_auc": comparison[best_name]["roc_auc"],
    }

    cross_dataset_metrics = (
        {
            "selected_model": best_name,
            "rf_to_kaggle": cross_comparison[best_name]["rf_to_kaggle"],
            "kaggle_to_rf": cross_comparison[best_name]["kaggle_to_rf"],
            "mean_accuracy": cross_comparison[best_name]["mean_accuracy"],
            "mean_macro_f1": cross_comparison[best_name]["mean_macro_f1"],
            "mean_roc_auc": cross_comparison[best_name]["mean_roc_auc"],
            "comparison": cross_comparison,
        }
        if has_cross_eval
        else None
    )

    X_train_orig = X_train[train_is_orig]
    orig_src = train_src[train_is_orig]
    similarity_audit = {
        "overall": _compute_similarity_audit(X_train_orig, X_test),
        "roboflow": _compute_similarity_audit(
            X_train_orig[orig_src == "roboflow"], X_test[rf_te_mask]
        ),
        "kaggle": _compute_similarity_audit(
            X_train_orig[orig_src == "kaggle"], X_test[kg_te_mask]
        ),
        "note": (
            "Split test internal berasal dari sesi pengambilan foto yang sama dengan train "
            "sehingga memiliki kemiripan kosinus tinggi (near-duplicate). Generalisasi nyata "
            "diukur melalui benchmark cross-dataset (Kaggle <-> Roboflow)."
        ),
    }

    source_breakdown = {
        "train": {
            "kaggle": int(np.sum(orig_src == "kaggle")),
            "roboflow": int(np.sum(orig_src == "roboflow")),
        },
        "test": {
            "kaggle": int(np.sum(kg_te_mask)),
            "roboflow": int(np.sum(rf_te_mask)),
        },
    }

    X_test_aug, y_test_aug, _ = _load_image_split(
        config.WATER_IMAGES_DIR / "test", augment=True, use_mobilenet=use_mobilenet
    )
    X_all = np.vstack([X_train, X_test_aug])
    y_all = np.concatenate([y_train, y_test_aug])
    final_pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", candidate_factories[best_name]())]
    )
    final_pipeline.fit(X_all, y_all)

    artifact = {
        "pipeline": final_pipeline,
        "selected_model": best_name,
        "selection_criterion": selection_criterion,
        "backbone": backbone,
        "use_mobilenet": use_mobilenet,
        "feature_dim": int(X_all.shape[1]),
        "labels": {0: "CLEAN", 1: "DIRTY"},
        "metrics": best_metrics,
        "cross_dataset_metrics": cross_dataset_metrics,
        "similarity_audit": similarity_audit,
        "source_breakdown": source_breakdown,
        "comparison": comparison,
        "train_rows": int(train_raw_count),
        "augmented_train_rows": int(len(X_train)),
        "test_rows": int(test_raw_count),
    }
    joblib.dump(artifact, config.WATER_IMAGE_MODEL_PATH)
    return {
        "selected_model": best_name,
        "selection_criterion": selection_criterion,
        "backbone": backbone,
        "feature_dim": int(X_all.shape[1]),
        "train_rows": int(train_raw_count),
        "augmented_train_rows": int(len(X_train)),
        "test_rows": int(test_raw_count),
        "source_breakdown": source_breakdown,
        "test_metrics": best_metrics,
        "cross_dataset_metrics": cross_dataset_metrics,
        "similarity_audit": similarity_audit,
        "comparison": comparison,
    }


def train_depot_models() -> dict:
    config.ensure_dirs()
    report = {"trained_at": datetime.now(timezone.utc).isoformat()}

    if config.DELIVERY_DATASET_PATH.exists():
        report["delivery_eta"] = train_delivery_model()
        print(f"[ok] Delivery ETA model disimpan di {config.DELIVERY_MODEL_PATH}")
    if config.WATER_TABULAR_DATASET_PATH.exists():
        report["water_tabular"] = train_water_tabular_model()
        print(f"[ok] Water tabular model disimpan di {config.WATER_TABULAR_MODEL_PATH}")
    if (config.WATER_IMAGES_DIR / "train").exists():
        report["water_image"] = train_water_image_model()
        print(f"[ok] Water image model disimpan di {config.WATER_IMAGE_MODEL_PATH}")

    config.DEPOT_ML_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
