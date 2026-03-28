# QC Failure Early Warning Final Report

## 1. Define the Problem Statement
The problem is late detection of quality control (QC) failures in process runs. In the current workflow, a run can consume substantial time and materials before final QC confirms failure.  
This capstone asks whether machine learning can estimate failure risk earlier using historical telemetry and metadata.

Goals:
- predict QC failure risk before end-of-run testing
- provide an interpretable risk score for engineering review
- reduce waste and improve process throughput

Challenges:
- failure events are rare (~1% prevalence)
- telemetry is noisy and high-dimensional
- validation must avoid time leakage

Potential benefits:
- earlier intervention on high-risk runs
- faster root-cause analysis
- better operational planning

## 2. Model Outcomes or Predictions
This is a **classification** problem using primarily **supervised learning**.

Model output:
- target label: `qc_fail` (0 = pass, 1 = fail)
- predicted probability of failure for each run
- thresholded alert/no-alert decision for operations

Additional unsupervised analysis (EDA stage):
- dimensionality reduction and clustering were used for exploratory pattern discovery, not final champion selection.

## 3. Data Acquisition
Data used:
- `data/run_metadata.csv` (run-level context, timestamps, QC outcome)
- `data/sensor_timeseries.csv` (time-indexed process telemetry)

Rationale for multiple sources:
- metadata captures contextual differences (equipment, recipe, operator, environment)
- telemetry captures process behavior over time
- combining both improves explanatory signal for failures

Dataset summary:
- 15,000 runs total
- 150 failures (1.0%)

Visualizations used to assess data potential:
- class distribution: `outputs/figures/eda_class_imbalance.png`
- pass/fail sensor trend overlays: `outputs/figures/eda_sensor_trends.png`
- correlation heatmap: `outputs/figures/eda_feature_correlation_heatmap.png`
- metadata risk distributions: `outputs/figures/eda_metadata_risk_distributions.png`

## 4. Data Preprocessing / Preparation

### 4a. Missing values and inconsistencies
Techniques used:
- schema validation for required columns
- timestamp parsing/coercion for run start/end fields
- type coercion for numeric telemetry/metadata fields
- duplicate removal for telemetry (`run_id + time_idx`)
- metadata imputation:
  - numeric: median
  - categorical: most frequent / `UNKNOWN`
- sensor gap handling:
  - forward-fill within run
  - run-level median fallback
  - global median fallback
- outlier and noise controls:
  - Hampel clipping (within run)
  - rolling median smoothing
  - winsorization + IQR clipping

Quality outputs:
- `outputs/reports/data_quality_summary.csv`
- `outputs/reports/missingness_before_after.csv`
- `outputs/reports/row_retention_summary.csv`
- `outputs/reports/temporal_coverage_summary.csv`

### 4b. Train/test split method
- strict time-aware split:
  - oldest 80% for train/validation
  - newest 20% as final holdout test
- cross-validation on train block: `TimeSeriesSplit`

### 4c. Analysis and encoding steps
- feature engineering at run level:
  - mean/std/min/max/first/last/median
  - delta and slope features
  - robust features (IQR, MAD proxies)
  - event rates/counts and late-phase deltas
- multiple early-observation windows: 25%, 50%, 75%, 100%
- model preprocessing:
  - numeric: median imputation + robust scaling
  - categorical: most-frequent imputation + one-hot encoding

## 5. Modeling
Algorithms selected:
- Logistic Regression
- Random Forest
- HistGradientBoostingClassifier

Why these models:
- logistic regression: interpretable baseline
- random forest: nonlinear interactions and feature robustness
- hist gradient boosting: strong tabular performance with efficient training

Class-imbalance handling during training:
- kept all positive samples
- used priority negative sampling (stratified + hard negatives)

Hyperparameter tuning:
- `GridSearchCV` with bounded enhanced search space

## 6. Model Evaluation
Model family considered:
- classification models (primary)
- unsupervised methods for exploratory support (not for final deployment model)

Evaluation metrics:
- primary: **PR-AUC** (most appropriate for rare-event failure prediction)
- secondary: ROC-AUC, accuracy, balanced accuracy, precision, recall, F1, Brier score

Champion selection policy:
1. highest holdout PR-AUC
2. tie-break by holdout ROC-AUC
3. tie-break by recall at precision >= 0.80

Selected champion:
- `hist_gradient_boosting`

Current champion operating metrics (holdout):
- PR-AUC: 0.0133
- ROC-AUC: 0.6300
- Accuracy: 0.9563
- Balanced Accuracy: 0.5429
- Recall: 0.1250
- Precision: 0.0171

How optimal model was determined:
- model ranking prioritized PR-AUC under time-aware validation
- threshold policy in notebook 04 is configurable for operational objective (high-accuracy or balanced-accuracy modes)

## Supporting Artifacts
- `outputs/reports/model_leaderboard.csv`
- `outputs/reports/champion_holdout_metrics.csv`
- `outputs/reports/champion_model_card.md`
- `outputs/reports/final_recommendation.md`
