# Champion Model Card

## Model Identity
- Model: hist_gradient_boosting
- Selection rule: highest holdout PR-AUC, tie-break ROC-AUC, then recall at precision >= 0.80

## Performance (Holdout)
- PR-AUC: 0.0080
- ROC-AUC: 0.5711
- F1: 0.0000
- Recall: 0.0000
- Precision: 0.0000
- Balanced Accuracy: 0.5000
- Recall at precision >= 0.80: 0.0000
- Recommended operating threshold: 0.1792

## Top Permutation Features
- pressure_iqr
- pressure_mad
- operator_id
- agitation_speed_mean
- ph_iqr
- vibration_std
- temperature_std
- pressure_mean
- vibration_delta
- pressure_late_phase_delta

## Notes
- Validation strategy is chronological (time-aware split + TimeSeriesSplit CV).
- Threshold is tuned for high-precision review workflows.
