# Final Recommendation

The selected champion model is **hist_gradient_boosting** based on holdout PR-AUC-first ranking under time-aware validation.

Recommended deployment approach:
1. Score each active run with the champion model using only pre-defined non-leaky features.
2. Flag runs above probability threshold **0.1792** for process-engineering review.
3. Track precision/recall drift monthly and retrain on newly labeled runs.
4. Use top permutation features to prioritize root-cause investigations.

This policy prioritizes precision-aware intervention while preserving recall on high-risk QC failures.
