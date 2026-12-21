"""Shared training, 5-fold cross-validation, and constraint-evaluation helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.preprocessing import RISK_LABELS, RISK_TO_ID, SEED

HIGH_ID = RISK_TO_ID["High"]


def load_processed_splits(processed_dir: Path) -> dict[str, Any]:
    """Load identical preprocessed train/val/test splits and metadata."""
    data = np.load(processed_dir / "splits.npz")
    with open(processed_dir / "feature_spec.json", encoding="utf-8") as f:
        spec = json.load(f)
    meta_val = pd.read_parquet(processed_dir / "meta_val.parquet")
    meta_test = pd.read_parquet(processed_dir / "meta_test.parquet")
    return {
        "X_train": data["X_train"],
        "y_train": data["y_train"],
        "X_val": data["X_val"],
        "y_val": data["y_val"],
        "X_test": data["X_test"],
        "y_test": data["y_test"],
        "spec": spec,
        "meta_val": meta_val,
        "meta_test": meta_test,
    }


def predict_with_high_threshold(
    probs: np.ndarray, high_threshold: float | None = None
) -> np.ndarray:
    """Predict risk class using standard argmax or an elevated High-Risk sensitivity cutoff."""
    if high_threshold is None:
        return np.argmax(probs, axis=1)
    preds = np.argmax(probs[:, :2], axis=1)
    preds[probs[:, HIGH_ID] >= high_threshold] = HIGH_ID
    return preds


def measure_cpu_latency_ms(model: Any, X: np.ndarray, n_samples: int = 100) -> float:
    """Measure average single-patient CPU inference latency in milliseconds."""
    n = min(n_samples, len(X))
    t0 = time.perf_counter()
    for i in range(n):
        row = X[i : i + 1]
        if hasattr(model, "predict_proba"):
            model.predict_proba(row)
        else:
            model.predict(row)
    return (time.perf_counter() - t0) * 1000.0 / max(n, 1)


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, latency_ms: float
) -> dict[str, Any]:
    """Compute overall, per-class, and client-constraint metrics."""
    per_recall = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    per_prec = precision_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    acc = float(accuracy_score(y_true, y_pred))
    hr_recall = float(per_recall[HIGH_ID])
    return {
        "accuracy": acc,
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "high_risk_recall": hr_recall,
        "high_risk_precision": float(per_prec[HIGH_ID]),
        "high_risk_f1": float(per_f1[HIGH_ID]),
        "per_class_recall": {RISK_LABELS[i]: float(per_recall[i]) for i in range(3)},
        "per_class_precision": {RISK_LABELS[i]: float(per_prec[i]) for i in range(3)},
        "per_class_f1": {RISK_LABELS[i]: float(per_f1[i]) for i in range(3)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "latency_ms": float(latency_ms),
        "meets_constraints": bool(hr_recall >= 0.92 and acc >= 0.85 and latency_ms <= 2000.0),
    }


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    high_threshold: float | None = None,
) -> dict[str, Any]:
    """Run prediction, latency benchmark, and metric computation on a split."""
    if high_threshold is not None and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        y_pred = predict_with_high_threshold(probs, high_threshold)
    else:
        y_pred = model.predict(X)
    latency_ms = measure_cpu_latency_ms(model, X)
    return evaluate_predictions(y_true, y_pred, latency_ms)


def run_5fold_cv(estimator: Any, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute 5-fold stratified CV accuracy and macro-F1 (mean and SD)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(
        estimator, X, y, cv=cv, scoring=["accuracy", "f1_macro", "recall_macro"], n_jobs=-1
    )
    return {
        "cv_acc_mean": float(scores["test_accuracy"].mean()),
        "cv_acc_sd": float(scores["test_accuracy"].std()),
        "cv_f1_mean": float(scores["test_f1_macro"].mean()),
        "cv_f1_sd": float(scores["test_f1_macro"].std()),
        "cv_recall_mean": float(scores["test_recall_macro"].mean()),
        "cv_recall_sd": float(scores["test_recall_macro"].std()),
    }


def save_artifact(obj: Any, path: Path) -> None:
    """Save a trained model or report dictionary with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
