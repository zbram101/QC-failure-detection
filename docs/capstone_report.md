# Using AI and Machine Learning to Predict Quality Control Failure in Bioprocess Runs

## Introduction
Artificial intelligence and machine learning are increasingly used to support decision-making in scientific and industrial operations. In bioprocess environments, large volumes of sensor telemetry and run metadata are generated across each batch. These data can be leveraged to identify patterns associated with quality control (QC) failure before a run is complete.

This capstone investigates whether historical bioprocess sensor data and run metadata can predict the likelihood of QC failure early enough to support operational intervention.

## Problem Statement
QC failures are often confirmed near the end of a run after substantial time and material investment. This delays corrective action and increases cost. A predictive model that flags high-risk runs earlier can improve throughput, reduce waste, and accelerate root-cause analysis.

Research question:

Can historical bioprocess sensor data and run metadata be used to predict the likelihood of quality control failure before a run is completed?

## Data Inputs
The project uses three data categories:

1. Sensor and time-series telemetry: temperature, pH, dissolved oxygen, pressure, flow rate, agitation speed, vibration, calibration flags, and alarm codes.
2. Run metadata: assay/process type, instrument/operator IDs, setpoints, environmental conditions, and maintenance/material context.
3. QC labels: binary pass/fail target (`qc_fail`).

## Methods
This repo implements an end-to-end workflow:

1. Feature engineering from time-series signals (mean, std, min, max, first/last, delta, slope).
2. PCA + K-means clustering for exploratory failure-mode discovery.
3. Regularized logistic regression (L1/L2, tuned by cross-validated ROC-AUC) for interpretable pass/fail prediction.
4. Early-warning evaluation by training/evaluating models at partial-run windows (25%, 50%, 75%, 100%).
5. Isolation Forest anomaly layer as a complementary early risk signal.

## Evaluation Metrics
Primary metrics:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Business Value
An early-risk model can:
- Reduce wasted materials and run time
- Improve throughput
- Enable earlier process intervention
- Support faster troubleshooting and root-cause analysis
- Increase confidence in operational decisions

## Limitations
- Real-world data quality may vary (missingness, drift, inconsistent instrumentation).
- QC failures may be infrequent, causing class imbalance.
- Time-series structure introduces temporal complexity and potential leakage risk if not handled carefully.
- In regulated settings, interpretability and traceability are essential.

## Reproducibility Notes
This repo is runnable without private data through synthetic data generation. For production-like evaluation, replace synthetic CSVs with real historical run data following the expected schema in `data/README.md`.

## Results
Run the pipeline and report metrics from:
- `outputs/reports/summary_metrics.json`
- `outputs/reports/early_warning_metrics.csv`
- `outputs/reports/cluster_failure_rates.csv`

