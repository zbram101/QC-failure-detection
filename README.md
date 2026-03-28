# QC Failure Early Warning: Business Report

## Executive Summary
This project delivers an AI-based early warning system that estimates which process runs are at higher risk of final QC failure.  
The business goal is to reduce waste, improve throughput, and help teams intervene earlier.

## Business Problem
QC failures are typically confirmed late in the process. By that point, time, labor, and materials are already spent.  
A risk score generated earlier in the run enables better decisions:
- review high-risk runs sooner
- prioritize engineering investigation
- avoid spending resources on likely failures

## What We Built
- A notebook-based analytics workflow that cleans process data, engineers run-level features, trains multiple ML models, and selects one champion model.
- A final recommendation notebook that provides an operating threshold and error review.

Notebook flow:
1. `notebooks/01_data_cleaning_and_validation.ipynb`
2. `notebooks/02_eda_and_feature_engineering.ipynb`
3. `notebooks/03_model_training_and_tuning.ipynb`
4. `notebooks/04_model_comparison_and_recommendation.ipynb`

## Data Used
- `data/run_metadata.csv`
- `data/sensor_timeseries.csv`


## Current Model Performance (Business View)
Champion model: `hist_gradient_boosting`

Latest holdout operating metrics:
- Accuracy: 95.63%
- ROC-AUC: 0.63
- PR-AUC: 0.0133
- Recall: 12.5%
- Precision: 1.71%

How to interpret this:
- Overall accuracy is high, but rare-event prediction requires focusing on precision/recall tradeoffs.
- The model is currently better as a **risk-ranking/triage tool** than as a strict pass/fail gate.

## How to Use This in Your Business
Recommended operating model:
1. Score each active run and rank by failure risk.
2. Trigger engineer review for runs above the chosen threshold.
3. Use alerts as decision support, not full automation.
4. Track alert outcomes monthly and retrain with newly labeled data.

Where this adds value today:
- Prioritizes limited engineering capacity
- Improves visibility into high-risk runs
- Creates a structured process for earlier intervention

## What Would Improve Business Value Next
1. Increase number of known failure examples in training data.
2. Add more process-context features (phase behavior, sequence patterns, richer alarm history).
3. Continue threshold tuning based on business cost of false positives vs false negatives.
4. Monitor drift and retrain on a regular schedule.

