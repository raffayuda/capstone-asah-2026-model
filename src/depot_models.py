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


def _load_image_split(
    split_dir: Path,
    *,
    augment: bool = False,
    use_mobilenet: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    xs, ys = [], []
    raw_count = 0
    label_map = [("Clean-samples", 0), ("Dirty-samples", 1)]
    for folder, label in label_map:
        folder_path = split_dir / folder
        if not folder_path.exists():
            continue
        for file_path in sorted(folder_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                raw_count += 1
                with Image.open(file_path) as img:
                    views = augment_water_image(img) if augment else [img]
                    for view in views:
                        vec, _ = extract_image_features_and_stats(view, use_mobilenet=use_mobilenet)
                        xs.append(vec)
                        ys.append(label)
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=int), raw_count


def train_water_image_model() -> dict:
    use_mobilenet = has_mobilenet_backbone()
    backbone = "mobilenet_v3_small+color" if use_mobilenet else "color_stats_only"

    X_train, y_train, train_raw_count = _load_image_split(
        config.WATER_IMAGES_DIR / "train", augment=True, use_mobilenet=use_mobilenet
    )
    X_test, y_test, test_raw_count = _load_image_split(
        config.WATER_IMAGES_DIR / "test", augment=False, use_mobilenet=use_mobilenet
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, C=0.3, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
        "svm_rbf": SVC(
            C=1.5, kernel="rbf", probability=True, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, class_weight="balanced", random_state=config.RANDOM_SEED
        ),
    }

    best_name = None
    best_metrics = None
    comparison = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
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
        if best_metrics is None or (macro_f1, roc_auc, acc) > (
            best_metrics["macro_f1"],
            best_metrics["roc_auc"],
            best_metrics["accuracy"],
        ):
            best_name = name
            best_metrics = comparison[name]

    X_test_aug, y_test_aug, _ = _load_image_split(
        config.WATER_IMAGES_DIR / "test", augment=True, use_mobilenet=use_mobilenet
    )
    X_all = np.vstack([X_train, X_test_aug])
    y_all = np.concatenate([y_train, y_test_aug])
    final_pipeline = Pipeline([("scaler", StandardScaler()), ("model", candidates[best_name])])
    final_pipeline.fit(X_all, y_all)

    artifact = {
        "pipeline": final_pipeline,
        "selected_model": best_name,
        "backbone": backbone,
        "use_mobilenet": use_mobilenet,
        "feature_dim": int(X_all.shape[1]),
        "labels": {0: "CLEAN", 1: "DIRTY"},
        "metrics": best_metrics,
        "comparison": comparison,
        "train_rows": int(train_raw_count),
        "augmented_train_rows": int(len(X_train)),
        "test_rows": int(test_raw_count),
    }
    joblib.dump(artifact, config.WATER_IMAGE_MODEL_PATH)
    return {
        "selected_model": best_name,
        "backbone": backbone,
        "feature_dim": int(X_all.shape[1]),
        "train_rows": int(train_raw_count),
        "augmented_train_rows": int(len(X_train)),
        "test_rows": int(test_raw_count),
        "test_metrics": best_metrics,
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
