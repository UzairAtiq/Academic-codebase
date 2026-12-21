# Pediatric Disease Risk Stratification System (AIC-301)

CPU-only Machine Learning triage decision-support system for pediatric outpatients (`AGE <= 12`), trained on the DDXPlus dataset under an illustrative PIMS Children's Hospital workflow.

## Structure
- `src/preprocessing.py` — DDXPlus loading, `AGE <= 12` filtering, risk-category mapping (`High`, `Moderate`, `Low`), cleaning, derived clinical features, and feature vectorization.
- `src/training.py` — 5-fold stratified CV, evaluation metrics, High-Risk recall/accuracy/latency constraint checks, and artifact persistence.
- `src/inference.py` — Real-time CPU inference (`<= 2s`), confidence scores, top-3 contributing features, and clinical disclaimer.
- `01_data_cleaning_eda_engineering.ipynb` — Data cleaning, EDA, derived features, and preprocessing strategy comparison.
- `models/01_logistic_regression.ipynb` — Tuned Logistic Regression with 5-fold CV.
- `models/02_decision_tree.ipynb` — Tuned CART Decision Tree with 5-fold CV.
- `models/03_svm.ipynb` — Tuned LinearSVC + probability calibration with 5-fold CV.
- `02_evaluation_interpretability_bias.ipynb` — Model comparison, constraint verification, interpretability, demographic bias analysis/mitigation, and ethics.
- `ui/` — Minimal HTML/CSS/JS triage interface (`index.html`, `styles.css`) served by `app.py`.
- `report/` — Word (`.docx`) and PDF (`.pdf`) project report with 2D visual diagrams and matching metric tables.

## Quick Run
```powershell
.\.venv\Scripts\python.exe ui\app.py
```
Open `http://127.0.0.1:5000` in your browser.
