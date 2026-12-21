"""Data loading, cleaning, risk mapping, and feature engineering for DDXPlus pediatric triage."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
RISK_LABELS = ["Low", "Moderate", "High"]
RISK_TO_ID = {name: i for i, name in enumerate(RISK_LABELS)}

# Six High-Risk pediatric conditions explicitly named in the project specification.
HIGH_RISK_PATHOLOGIES = {
    "Pneumonia",
    "Bronchiolitis",
    "Croup",
    "Whooping cough",
    "Epiglottitis",
    "Anaphylaxis",
}

RESPIRATORY_CODES = {
    "E_64", "E_66", "E_67", "E_77", "E_112", "E_128",
    "E_181", "E_194", "E_201", "E_202", "E_203", "E_212", "E_214",
}

NUMERIC_SCALE_CODES = {
    "E_56": "pain_intensity",
    "E_58": "pain_precision",
    "E_59": "pain_onset_speed",
    "E_132": "rash_swelling",
    "E_134": "rash_pain",
    "E_136": "itch_severity",
}

ALLERGY_AIRWAY_CODES = {"E_42", "E_65", "E_128", "E_151", "E_194", "E_212"}


def load_metadata(raw_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load DDXPlus condition and evidence metadata dictionaries."""
    with open(raw_dir / "release_conditions.json", encoding="utf-8") as f:
        conditions = json.load(f)
    with open(raw_dir / "release_evidences.json", encoding="utf-8") as f:
        evidences = json.load(f)
    return conditions, evidences


def map_risk_category(pathology: str, conditions: dict[str, Any]) -> str:
    """Map a DDXPlus diagnosis to High, Moderate, or Low pediatric risk."""
    if pathology in HIGH_RISK_PATHOLOGIES:
        return "High"
    severity = conditions.get(pathology, {}).get("severity", 5)
    return "Moderate" if severity <= 3 else "Low"


def load_pediatric_split(csv_path: Path, conditions: dict[str, Any]) -> pd.DataFrame:
    """Load one DDXPlus split, filter to age <= 12, clean fields, and attach risk labels."""
    df = pd.read_csv(csv_path)
    df = df[df["AGE"].le(12) & df["AGE"].ge(0)].copy()

    # Impute missing walk-in demographic fields safely before feature extraction.
    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce").fillna(df["AGE"].median()).clip(0, 12)
    sex_mode = df["SEX"].mode().iloc[0] if not df["SEX"].mode().empty else "F"
    df["SEX"] = df["SEX"].fillna(sex_mode).where(df["SEX"].isin(["F", "M"]), sex_mode)
    df["INITIAL_EVIDENCE"] = df["INITIAL_EVIDENCE"].fillna("UNKNOWN")
    df["EVIDENCES"] = df["EVIDENCES"].fillna("[]")

    df["risk_category"] = df["PATHOLOGY"].map(lambda p: map_risk_category(p, conditions))
    df["risk_id"] = df["risk_category"].map(RISK_TO_ID)
    return df.reset_index(drop=True)


def build_feature_spec(evidences: dict[str, Any], train_df: pd.DataFrame) -> dict[str, Any]:
    """Build deterministic feature column order from training data and evidence metadata."""
    base_codes = sorted(evidences.keys())
    antecedent_codes = [c for c in base_codes if evidences[c].get("is_antecedent", False)]
    symptom_codes = [c for c in base_codes if not evidences[c].get("is_antecedent", False)]
    initial_codes = sorted(train_df["INITIAL_EVIDENCE"].unique().tolist())

    derived_cols = [
        "symptom_count",
        "antecedent_count",
        "respiratory_count",
        "allergy_airway_count",
        "is_infant_toddler",
        "fever_and_resp",
    ]
    numeric_cols = ["AGE", *NUMERIC_SCALE_CODES.values(), *derived_cols]
    feature_names = (
        ["AGE", "sex_M"]
        + list(NUMERIC_SCALE_CODES.values())
        + derived_cols
        + [f"ev_{c}" for c in base_codes]
        + [f"init_{c}" for c in initial_codes]
    )
    readable_names = {
        "AGE": "Age (years)",
        "sex_M": "Sex (Male)",
        "symptom_count": "Total active symptoms",
        "antecedent_count": "Medical history / antecedents count",
        "respiratory_count": "Respiratory symptom count",
        "allergy_airway_count": "Airway / anaphylaxis red-flag count",
        "is_infant_toddler": "Age <= 3 (infant/toddler)",
        "fever_and_resp": "Fever + respiratory symptom",
    }
    for code, alias in NUMERIC_SCALE_CODES.items():
        readable_names[alias] = evidences[code]["question_en"].rstrip("?:")
    for c in base_codes:
        readable_names[f"ev_{c}"] = evidences[c]["question_en"].rstrip("?:")
    for c in initial_codes:
        q = evidences[c]["question_en"].rstrip("?:") if c in evidences else c
        readable_names[f"init_{c}"] = f"Primary complaint: {q}"

    return {
        "base_codes": base_codes,
        "antecedent_codes": antecedent_codes,
        "symptom_codes": symptom_codes,
        "initial_codes": initial_codes,
        "numeric_cols": numeric_cols,
        "feature_names": feature_names,
        "readable_names": readable_names,
    }


def _parse_tokens(raw_evidences: Any) -> list[str]:
    if isinstance(raw_evidences, list):
        return raw_evidences
    try:
        parsed = ast.literal_eval(str(raw_evidences))
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def transform_dataframe(df: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Vectorize cleaned pediatric rows into a float32 feature matrix."""
    feature_names = spec["feature_names"]
    col_idx = {name: i for i, name in enumerate(feature_names)}
    antecedents = set(spec["antecedent_codes"])
    symptoms = set(spec["symptom_codes"])
    X = np.zeros((len(df), len(feature_names)), dtype=np.float32)

    ages = df["AGE"].to_numpy(dtype=np.float32)
    sex_m = (df["SEX"] == "M").to_numpy(dtype=np.float32)
    X[:, col_idx["AGE"]] = ages
    X[:, col_idx["sex_M"]] = sex_m
    X[:, col_idx["is_infant_toddler"]] = (ages <= 3).astype(np.float32)

    init_vals = df["INITIAL_EVIDENCE"].tolist()
    ev_rows = df["EVIDENCES"].tolist()

    for row_i, (ev_raw, init_code) in enumerate(zip(ev_rows, init_vals)):
        init_key = f"init_{init_code}"
        if init_key in col_idx:
            X[row_i, col_idx[init_key]] = 1.0

        seen_base: set[str] = set()
        for tok in _parse_tokens(ev_raw):
            parts = tok.split("_@_")
            base = parts[0]
            seen_base.add(base)
            ev_key = f"ev_{base}"
            if ev_key in col_idx:
                X[row_i, col_idx[ev_key]] = 1.0
            if len(parts) > 1 and base in NUMERIC_SCALE_CODES:
                try:
                    X[row_i, col_idx[NUMERIC_SCALE_CODES[base]]] = float(parts[1])
                except ValueError:
                    pass

        sym_cnt = len(seen_base & symptoms)
        ant_cnt = len(seen_base & antecedents)
        resp_cnt = len(seen_base & RESPIRATORY_CODES)
        red_cnt = len(seen_base & ALLERGY_AIRWAY_CODES)
        X[row_i, col_idx["symptom_count"]] = sym_cnt
        X[row_i, col_idx["antecedent_count"]] = ant_cnt
        X[row_i, col_idx["respiratory_count"]] = resp_cnt
        X[row_i, col_idx["allergy_airway_count"]] = red_cnt
        X[row_i, col_idx["fever_and_resp"]] = 1.0 if ("E_91" in seen_base and resp_cnt > 0) else 0.0

    return X


def transform_single_patient(patient: dict[str, Any], spec: dict[str, Any]) -> np.ndarray:
    """Transform one UI/API patient dict into a 1-row float32 feature array."""
    age = float(np.clip(float(patient.get("age", 5)), 0, 12))
    sex = patient.get("sex", "F")
    sex = sex if sex in ("F", "M") else "F"
    ev_list = list(patient.get("evidences", []))
    if patient.get("vaccinated") is True and "E_209" not in ev_list:
        ev_list.append("E_209")
    init_ev = patient.get("initial_evidence") or (ev_list[0] if ev_list else "UNKNOWN")

    row = pd.DataFrame([{
        "AGE": age,
        "SEX": sex,
        "INITIAL_EVIDENCE": init_ev,
        "EVIDENCES": ev_list,
    }])
    return transform_dataframe(row, spec)
