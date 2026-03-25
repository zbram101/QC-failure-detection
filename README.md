# AI/ML Capstone: Predicting QC Failure in Bioprocess Runs

This repository is a submission-ready capstone project for AI/ML certification.

It demonstrates how to use historical bioprocess telemetry and run metadata to predict quality control (QC) failure risk before process completion.

## Project Goal

Build an interpretable and reproducible ML workflow that answers:

Can historical bioprocess sensor data and run metadata be used to predict the likelihood of QC failure before a run is completed?

## What This Repo Includes

- Synthetic data generator (for reproducible execution without private data)
- Time-series feature engineering pipeline
- PCA + K-means exploratory analysis
- Regularized logistic regression (L1/L2) with hyperparameter tuning
- Early-warning evaluation at partial-run windows
- Isolation Forest anomaly scoring layer
- Automated report, figures, and artifact export

## Repository Structure

```text
.
├── data/
│   └── README.md
├── docs/
│   └── capstone_report.md
├── outputs/                  # generated at runtime
├── scripts/
│   └── run_pipeline.py
├── src/
│   └── qc_failure_prediction/
│       ├── cli.py
│       ├── features.py
│       ├── modeling.py
│       └── synthetic_data.py
├── tests/
│   └── test_features.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run End-to-End Pipeline

```bash
python -m qc_failure_prediction.cli --force-generate --n-runs 700 --run-length 120 --seed 42
```

Equivalent wrapper:

```bash
python scripts/run_pipeline.py --force-generate
```

## Outputs

After execution, generated artifacts are written to `outputs/`:

- `outputs/reports/summary_metrics.json`: core model metrics and best settings
- `outputs/reports/results_summary.md`: human-readable summary
- `outputs/reports/test_predictions.csv`: logistic model test probabilities
- `outputs/reports/early_warning_metrics.csv`: ROC-AUC/precision/recall across partial windows
- `outputs/reports/cluster_failure_rates.csv`: cluster-level failure proportions
- `outputs/reports/pca_cluster_assignments.csv`: PCA coordinates and cluster labels
- `outputs/reports/anomaly_scores.csv`: anomaly layer scores and flags
- `outputs/figures/logistic_roc_curve.png`
- `outputs/figures/pca_clusters.png`
- `outputs/figures/early_warning_roc_auc.png`
- `outputs/artifacts/logistic_model.joblib`

## Using Real Data

Place your real CSV files in `data/` with these names:

- `run_metadata.csv`
- `sensor_timeseries.csv`

Expected schemas are documented in `data/README.md`.

Then run:

```bash
python -m qc_failure_prediction.cli --seed 42
```

## Testing

```bash
pytest -q
```

## Capstone Write-Up

Use `docs/capstone_report.md` as your report narrative. It aligns with:
- Problem statement and business value
- Data requirements
- PCA/clustering, logistic regression, and early-warning methods
- Evaluation and limitations

