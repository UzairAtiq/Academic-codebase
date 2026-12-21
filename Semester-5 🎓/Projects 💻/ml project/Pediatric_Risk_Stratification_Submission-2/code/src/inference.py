"""CPU inference, confidence scoring, and per-patient top-3 feature explanations."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.preprocessing import RISK_LABELS, RISK_TO_ID, transform_single_patient

DISCLAIMER = (
    "Decision-support tool only — not a replacement for clinical examination or medical diagnosis."
)
HIGH_ID = RISK_TO_ID["High"]


def load_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load serialized model bundle (model, feature_spec, threshold config)."""
    return joblib.load(bundle_path)


def _linear_step(model: Any) -> Any | None:
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "coef_"):
                return step
            if hasattr(step, "calibrated_classifiers_"):
                return step.calibrated_classifiers_[0].estimator
    if hasattr(model, "coef_"):
        return model
    if hasattr(model, "calibrated_classifiers_"):
        return model.calibrated_classifiers_[0].estimator
    return None


def _tree_step(model: Any) -> Any | None:
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "feature_importances_"):
                return step
    if hasattr(model, "feature_importances_"):
        return model
    return None


def _scaled_vector(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "named_steps"):
        arr = x
        for name, step in list(model.named_steps.items())[:-1]:
            if step is not None and hasattr(step, "transform"):
                arr = step.transform(arr)
        return arr[0]
    return x[0]


def top_k_features_for_patient(
    model: Any,
    x: np.ndarray,
    pred_id: int,
    spec: dict[str, Any],
    k: int = 3,
) -> list[dict[str, Any]]:
    """Return the top-k contributing active features for a single patient prediction."""
    feat_names = spec["feature_names"]
    readable = spec["readable_names"]
    raw_row = x[0]

    lin = _linear_step(model)
    tree = _tree_step(model)

    if lin is not None:
        vec = _scaled_vector(model, x)
        scores = lin.coef_[pred_id] * vec
        # Prioritize active symptoms/demographics that push toward the predicted class.
        active = [
            i for i, v in enumerate(raw_row)
            if v > 0 and not feat_names[i].startswith("init_")
        ]
        ranked = sorted(active, key=lambda i: float(scores[i]), reverse=True)
    elif tree is not None:
        importances = tree.feature_importances_
        active = [
            i for i, v in enumerate(raw_row)
            if v > 0 and not feat_names[i].startswith("init_")
        ]
        ranked = sorted(active, key=lambda i: float(importances[i]), reverse=True)
        scores = importances
    else:
        active = [i for i, v in enumerate(raw_row) if v > 0]
        ranked = active
        scores = raw_row

    out: list[dict[str, Any]] = []
    for idx in ranked[:k]:
        fname = feat_names[idx]
        out.append({
            "feature": fname,
            "label": readable.get(fname, fname),
            "value": float(raw_row[idx]),
            "impact": round(float(scores[idx]), 4),
        })
    return out


def predict_patient(patient: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Run real-time CPU prediction for a single patient with confidence and top-3 reasons."""
    t0 = time.perf_counter()
    model = bundle["model"]
    spec = bundle["spec"]
    high_threshold = bundle.get("high_threshold")
    group_thresholds = bundle.get("group_thresholds")

    x = transform_single_patient(patient, spec)
    probs = model.predict_proba(x)[0]

    # Apply group-aware threshold if bias mitigation is active, else global high_threshold.
    age = float(patient.get("age", 5))
    sex = patient.get("sex", "F")
    age_grp = "0-3" if age <= 3 else ("4-7" if age <= 7 else "8-12")
    thr = high_threshold
    if group_thresholds and f"{sex}_{age_grp}" in group_thresholds:
        thr = group_thresholds[f"{sex}_{age_grp}"]

    if thr is not None and probs[HIGH_ID] >= thr:
        pred_id = HIGH_ID
    elif thr is not None:
        pred_id = int(np.argmax(probs[:2]))
    else:
        pred_id = int(np.argmax(probs))

    top3 = top_k_features_for_patient(model, x, pred_id, spec, k=3)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "risk_category": RISK_LABELS[pred_id],
        "confidence": round(float(probs[pred_id]), 4),
        "probabilities": {RISK_LABELS[i]: round(float(probs[i]), 4) for i in range(3)},
        "top_features": top3,
        "latency_ms": round(latency_ms, 2),
        "disclaimer": DISCLAIMER,
    }
