# MediPredict AI

**Smart Healthcare Disease Prediction Using Machine Learning**
BT60 · Final Year Capstone · IILM University · December 2026

> Academic research prototype only. Model scores are not medical diagnoses or clinically validated personal risk estimates. A negative result does not rule out disease.

## Overview

MediPredict AI brings three supervised learning modules into one local Flask application: diabetes, coronary heart disease and breast mass malignancy. It combines retrospective model evaluation with explainable assessments, separate screening and classification thresholds, and reproducible research artifacts.

## Highlights

- Three disease modules; five individual classifiers and a soft-voting ensemble compared.
- Validated single and batch REST inference; model version and latency displayed.
- Local feature-replacement explanations, training-range warnings and an experimental threshold simulator.
- Printable assessment reports (browser Save as PDF), recent history filters and CSV export.
- Research dashboard with eight metrics, confidence intervals where available, ROC curves, confusion matrices and seven research figures.
- SQLite audit history and basic browser security headers.

## Quick start (Windows PowerShell)

```powershell
git clone https://github.com/utkarsh-sh/Smart-Healthcare-Disease-Prediction-Using-Machine-Learning-.git
cd Smart-Healthcare-Disease-Prediction-Using-Machine-Learning-
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m app.api
```

Open http://127.0.0.1:5000/ . Use the supplied model artifacts; no retraining is required for the demo. Use a Python/scikit-learn environment matching the pinned dependencies. Only load trusted joblib files. If PowerShell activation is blocked, use `venv\Scripts\python.exe` directly.

```powershell
python -m playwright install chromium
python -m pytest -q
```

Optional research reproduction: `python -m src.train` regenerates trained artifacts; run only in a separate copy, not on the frozen submission. `python scripts/make_figures.py` regenerates research figures, and the enhanced static research JSON/figures must be synchronized if the experiments change.

## Recorded held-out results (decision threshold 0.5)

| Disease | Selected model | Test n | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | MCC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Diabetes | Soft-Voting Ensemble | 154 | 69.5% | 57.8% | 48.1% | 81.0% | 52.5% | 0.810 | 0.306 | 0.170 |
| Heart disease | SVM (RBF) | 61 | 85.2% | 88.0% | 78.6% | 90.9% | 83.0% | 0.911 | 0.704 | 0.116 |
| Breast cancer | SVM (RBF) | 114 | 97.4% | 97.6% | 95.2% | 98.6% | 96.4% | 0.989 | 0.943 | 0.031 |

Diabetes screening at 0.262 raises held-out recall from 48.1% to 88.9%, reducing false negatives from 28 to 6 while increasing false positives from 19 to 40. This is a threshold trade-off, not an improvement in model discrimination or clinical validation.

## Research protocol

Stratified 80/20 split (seed 42); 5-fold × 3 repeated baseline CV; five-fold ROC-AUC grid search; separate selection folds (seed 7); simpler model preferred for near ties within 0.002 AUC. Evaluate on the sealed hold-out, with 1,000 bootstrap resamples for selected confidence intervals. Screening threshold targets at least 90% out-of-fold training recall. Ten alternative splits, preprocessing ablations and permutation importance provide additional analysis.

## Architecture

```mermaid
flowchart LR
  A[Public datasets] --> B[Offline training]
  B --> C[Saved pipelines and metadata]
  B --> R[Research JSON and figures]
  C --> D[Prediction service]
  U[Browser dashboard] <--> F[Flask API]
  F <--> D
  F <--> S[(SQLite history)]
  R --> U
```

## REST API

| Method and route | Function |
|---|---|
| GET / | Dashboard |
| GET /api/health | Loaded modules and database status |
| GET /api/diseases | Metadata and examples |
| GET /api/diseases/<key> | Single disease metadata |
| POST /api/predict/<key> | Single prediction, explanation and audit log |
| POST /api/predict/<key>/batch | Up to 500 records; per-row validation errors |
| GET /api/history?limit=10 | Recent assessments |

Keys: `diabetes`, `heart`, `breast`. Example (PowerShell):

```powershell
$body = @{Pregnancies=4; Glucose=148; BloodPressure=60; SkinThickness=27; Insulin=318; BMI=30.9; DiabetesPedigreeFunction=0.15; Age=29} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict/diabetes -Method Post -ContentType application/json -Body $body
```

## Repository layout

| Path | Responsibility |
|---|---|
| `src/registry.py`, `src/transformers.py` | Feature schemas, loaders, missing-value handling |
| `src/modeling.py`, `src/metrics.py`, `src/train.py` | Training, evaluation, model selection |
| `src/predictor.py`, `src/store.py` | Inference, local explanations, SQLite history |
| `app/` | Flask API, security module, web UI and research assets |
| `models/` | Saved pipelines and metadata |
| `data/raw/` | Source CSV files |
| `reports/` | Research artifacts and software quality evidence |
| `tests/` | Unit, integration, training smoke and browser tests |
| `docs/DATA_CODEBOOK.md` | Dataset provenance and known coding defects |

## Final technical verification

Main application commit: `c9ecfcd` (30 November 2026). 130 tests passed, including 21 browser tests and eight security-header unit tests; final main run took 225.51 seconds. Earlier coverage run recorded 93% Python statement coverage (634/683). Local read-only HTTP benchmark: 120/120 successful requests, overall mean 14.78 ms, all four endpoint P95 values below 30 ms. These are observed local results, not production guarantees.

Evidence: `reports/final_test_results.xml`, `reports/final_coverage.json`, `reports/final_http_benchmark.json`, `reports/tables.md`.

## Limitations and responsible use

Pima cohort is demographically restricted; Cleveland data is small and has category-code and label-polarity concerns; WDBC requires derived FNA cell-nucleus measurements, not raw images or symptoms. Local feature effects are not causal or SHAP values. No external clinical validation, authentication or regulatory compliance is established. The SQLite log stores submitted feature values even though no direct patient identifiers are collected. Use only demonstration data, never real patient information, and keep the service local. Do not publish the local database or assessment exports.

## Team and attribution

BT60, IILM University. Team: Utkarsh Kishor, Ravi Raj, Nand Kishor Kumar, Krishna Kumar (as listed in the original repository README). Dataset and model provenance: see `docs/DATA_CODEBOOK.md`, the Pima Indians Diabetes dataset (UCI/NIDDK), UCI Cleveland Heart Disease dataset, and Wisconsin Diagnostic Breast Cancer via scikit-learn. No new license is asserted here.
