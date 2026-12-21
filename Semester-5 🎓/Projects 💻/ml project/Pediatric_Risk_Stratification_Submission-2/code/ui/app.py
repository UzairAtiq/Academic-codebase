"""Minimal Flask server for real-time pediatric triage predictions."""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import load_bundle, predict_patient

UI_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "models" / "artifacts" / "final_model.joblib"

app = Flask(__name__, static_folder=str(UI_DIR))
_BUNDLE = None


def get_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_bundle(BUNDLE_PATH)
    return _BUNDLE


@app.get("/")
def index():
    return send_from_directory(UI_DIR, "index.html")


@app.get("/styles.css")
def styles():
    return send_from_directory(UI_DIR, "styles.css")


@app.post("/predict")
def predict():
    payload = request.get_json(force=True, silent=True) or {}
    return jsonify(predict_patient(payload, get_bundle()))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
