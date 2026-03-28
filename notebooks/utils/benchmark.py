from __future__ import annotations

import json
import os
import inspect
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVC

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


@dataclass
class BenchmarkArtifacts:
    model_name: str
    estimator: Any
    best_params: Dict[str, Any]
    y_prob: np.ndarray
    y_pred: np.ndarray
    threshold_at_precision_floor: float
    recall_at_precision_floor: float
    calibration_method: str
    predictions_df: pd.DataFrame


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _make_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            # Robust scaler is less sensitive to heavy-tailed or clipped sensors.
            ("scaler", RobustScaler(quantile_range=(10.0, 90.0))),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipe, make_column_selector(dtype_exclude=np.number)),
        ]
    )
    return preprocessor


def _pipeline(model: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _make_preprocessor()),
            ("model", model),
        ]
    )


def _probability_scores(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        raw = estimator.decision_function(X)
        raw = np.asarray(raw, dtype=float)
        return 1.0 / (1.0 + np.exp(-raw))
    raise ValueError("Estimator must support predict_proba or decision_function.")


def _recall_at_precision_floor(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    precision_floor: float = 0.80,
) -> Tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    valid_idx = np.where(precision[:-1] >= precision_floor)[0]
    if valid_idx.size == 0:
        return 0.0, 1.0
    best_idx = valid_idx[np.argmax(recall[:-1][valid_idx])]
    threshold = float(thresholds[best_idx])
    return float(recall[:-1][best_idx]), threshold


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def _operational_threshold_from_train(
    y_train: np.ndarray,
    y_prob_train: np.ndarray,
    reference_prevalence: Optional[float] = None,
    min_alert_rate: float = 0.01,
    max_alert_rate: float = 0.10,
    prevalence_multiplier: float = 2.0,
) -> Tuple[float, float]:
    """
    Choose an operational threshold by targeting a manageable alert-rate derived
    from train prevalence (instead of fixed 0.5 in rare-event settings).
    """
    if reference_prevalence is None:
        prevalence = float(np.mean(y_train))
    else:
        prevalence = float(np.clip(reference_prevalence, 0.0, 1.0))
    target_alert_rate = np.clip(prevalence * prevalence_multiplier, min_alert_rate, max_alert_rate)
    threshold = float(np.quantile(y_prob_train, 1.0 - target_alert_rate))
    return threshold, float(target_alert_rate)


def make_time_aware_splits(
    df: pd.DataFrame,
    time_col: str,
    test_fraction: float = 0.2,
) -> Dict[str, Any]:
    """Create chronological train/test split with newest rows as holdout."""
    if time_col not in df.columns:
        raise ValueError(f"time column '{time_col}' missing from input dataframe.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1).")

    split_df = df.copy()
    split_df[time_col] = pd.to_datetime(split_df[time_col], errors="coerce")
    split_df = split_df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)
    n = len(split_df)
    if n < 10:
        raise ValueError("Need at least 10 rows for time-aware train/test split.")

    split_idx = int(np.floor(n * (1.0 - test_fraction)))
    split_idx = max(1, min(split_idx, n - 1))
    train_df = split_df.iloc[:split_idx].copy()
    test_df = split_df.iloc[split_idx:].copy()

    return {
        "train_df": train_df,
        "test_df": test_df,
        "train_index": train_df.index.to_numpy(),
        "test_index": test_df.index.to_numpy(),
        "cutoff_time": test_df[time_col].min(),
    }


def _allocate_counts(total: int, weights: pd.Series) -> pd.Series:
    """Allocate integer counts that sum to total according to non-negative weights."""
    if total <= 0 or weights.empty:
        return pd.Series(dtype=int)

    w = weights.clip(lower=0).astype(float)
    if float(w.sum()) <= 0:
        w = pd.Series(1.0, index=weights.index)

    expected = (w / w.sum()) * float(total)
    base = np.floor(expected).astype(int)
    remainder = expected - base

    shortfall = int(total - int(base.sum()))
    if shortfall > 0:
        order = remainder.sort_values(ascending=False).index.tolist()
        for key in order[:shortfall]:
            base.loc[key] += 1
    elif shortfall < 0:
        order = remainder.sort_values(ascending=True).index.tolist()
        for key in order[: abs(shortfall)]:
            if base.loc[key] > 0:
                base.loc[key] -= 1

    return base.astype(int)


def build_priority_training_sample(
    train_df: pd.DataFrame,
    target_col: str,
    time_col: str = "run_start_time",
    negative_to_positive_ratio: float = 10.0,
    min_negative_rows: int = 2500,
    hard_negative_fraction: float = 0.35,
    stratify_cols: Optional[Iterable[str]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a higher-signal training subset:
    - keep all positives
    - sample negatives by time/metadata strata
    - add hard negatives closest to positive profile in numeric feature space
    """
    if target_col not in train_df.columns:
        raise ValueError(f"target column '{target_col}' missing from train_df.")
    if negative_to_positive_ratio <= 0:
        raise ValueError("negative_to_positive_ratio must be > 0.")
    if not 0 <= hard_negative_fraction <= 1:
        raise ValueError("hard_negative_fraction must be in [0, 1].")

    df = train_df.copy()
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
    df = df[df[target_col].isin([0, 1])].copy()

    positives = df[df[target_col] == 1].copy()
    negatives = df[df[target_col] == 0].copy()

    summary: Dict[str, Any] = {
        "sampling_applied": True,
        "rows_before": int(len(df)),
        "rows_after": int(len(df)),
        "positives_before": int(len(positives)),
        "positives_after": int(len(positives)),
        "negatives_before": int(len(negatives)),
        "negatives_after": int(len(negatives)),
        "target_negative_rows": int(len(negatives)),
        "selected_stratified_negatives": 0,
        "selected_hard_negatives": 0,
        "negative_to_positive_ratio_before": float(len(negatives) / max(len(positives), 1)),
        "negative_to_positive_ratio_after": float(len(negatives) / max(len(positives), 1)),
        "stratify_cols_used": "",
        "hard_negative_fraction": float(hard_negative_fraction),
    }

    if positives.empty or negatives.empty:
        summary["sampling_applied"] = False
        report_df = pd.DataFrame([summary])
        return df.sort_values(time_col) if time_col in df.columns else df, report_df

    target_negatives = int(
        min(
            len(negatives),
            max(min_negative_rows, int(np.ceil(len(positives) * negative_to_positive_ratio))),
        )
    )
    summary["target_negative_rows"] = target_negatives

    if target_negatives >= len(negatives):
        sampled = pd.concat([positives, negatives], axis=0).copy()
        if time_col in sampled.columns:
            sampled = sampled.sort_values(time_col).reset_index(drop=True)
        else:
            sampled = sampled.reset_index(drop=True)
        report_df = pd.DataFrame([summary])
        return sampled, report_df

    rng = np.random.RandomState(random_state)
    working = df.copy()

    default_strata = ["assay_type", "recipe_type", "instrument_id", "operator_id"]
    candidate_strata = list(stratify_cols) if stratify_cols is not None else default_strata
    strata_cols = [c for c in candidate_strata if c in working.columns]

    if time_col in working.columns:
        ordered = pd.to_datetime(working[time_col], errors="coerce")
        valid_time = int(ordered.notna().sum())
        if valid_time >= 2:
            order_rank = ordered.fillna(ordered.min()).rank(method="first")
            n_time_bins = int(max(2, min(10, np.sqrt(max(len(working), 1)))))
            if n_time_bins >= 2:
                working["_time_bin"] = pd.qcut(
                    order_rank,
                    q=n_time_bins,
                    labels=False,
                    duplicates="drop",
                ).astype("Int64")
                strata_cols = strata_cols + ["_time_bin"]

    if strata_cols:
        for col in strata_cols:
            working[col] = working[col].fillna("UNKNOWN").astype(str).replace({"nan": "UNKNOWN", "": "UNKNOWN"})
        working["_stratum"] = working[strata_cols].agg("|".join, axis=1)
    else:
        working["_stratum"] = "GLOBAL"

    pos_w = working[working[target_col] == 1]
    neg_w = working[working[target_col] == 0]

    n_hard = int(np.floor(target_negatives * hard_negative_fraction))
    n_hard = min(n_hard, len(neg_w))
    n_strat = max(0, target_negatives - n_hard)

    pos_counts = pos_w["_stratum"].value_counts()
    strat_alloc = _allocate_counts(n_strat, pos_counts)

    selected_indices: set[int] = set()
    selected_strat_count = 0

    for stratum, n_needed in strat_alloc.items():
        if n_needed <= 0:
            continue
        pool = neg_w[neg_w["_stratum"] == stratum]
        if pool.empty:
            continue
        n_take = int(min(n_needed, len(pool)))
        chosen = pool.sample(n=n_take, replace=False, random_state=int(rng.randint(0, 2**31 - 1))).index.tolist()
        selected_indices.update(int(i) for i in chosen)
        selected_strat_count += int(len(chosen))

    # Fill any missing stratified quota from remaining negatives.
    if selected_strat_count < n_strat:
        need = int(n_strat - selected_strat_count)
        remaining = neg_w.loc[~neg_w.index.isin(selected_indices)]
        if not remaining.empty:
            n_take = int(min(need, len(remaining)))
            chosen = remaining.sample(n=n_take, replace=False, random_state=int(rng.randint(0, 2**31 - 1))).index.tolist()
            selected_indices.update(int(i) for i in chosen)
            selected_strat_count += int(len(chosen))

    selected_hard_count = 0
    if n_hard > 0:
        numeric_cols = [
            c
            for c in working.select_dtypes(include=np.number).columns
            if c not in {target_col} and c != "_time_bin"
        ]
        remaining = neg_w.loc[~neg_w.index.isin(selected_indices)]
        if numeric_cols and not remaining.empty:
            pos_num = pos_w[numeric_cols].copy()
            neg_num = remaining[numeric_cols].copy()
            med = pos_num.median(numeric_only=True)
            iqr = (pos_num.quantile(0.75, numeric_only=True) - pos_num.quantile(0.25, numeric_only=True)).replace(0, 1.0)
            pos_num = pos_num.fillna(med)
            neg_num = neg_num.fillna(med)
            center = pos_num.median(numeric_only=True)
            dist = ((neg_num - center) / iqr).pow(2).sum(axis=1)
            hard_idx = dist.sort_values(ascending=True).head(n_hard).index.tolist()
            selected_indices.update(int(i) for i in hard_idx)
            selected_hard_count = int(len(hard_idx))
        elif not remaining.empty:
            n_take = int(min(n_hard, len(remaining)))
            chosen = remaining.sample(n=n_take, replace=False, random_state=int(rng.randint(0, 2**31 - 1))).index.tolist()
            selected_indices.update(int(i) for i in chosen)
            selected_hard_count = int(len(chosen))

    # Final top-up to hit target size if needed.
    selected_neg = neg_w.loc[neg_w.index.isin(selected_indices)]
    if len(selected_neg) < target_negatives:
        need = int(target_negatives - len(selected_neg))
        remaining = neg_w.loc[~neg_w.index.isin(selected_indices)]
        if not remaining.empty:
            n_take = int(min(need, len(remaining)))
            chosen = remaining.sample(n=n_take, replace=False, random_state=int(rng.randint(0, 2**31 - 1))).index.tolist()
            selected_indices.update(int(i) for i in chosen)
            selected_neg = neg_w.loc[neg_w.index.isin(selected_indices)]

    selected_neg = selected_neg.head(target_negatives).copy()
    sampled = pd.concat([pos_w, selected_neg], axis=0).copy()
    if time_col in sampled.columns:
        sampled = sampled.sort_values(time_col)
    sampled = sampled.drop(columns=[c for c in ["_time_bin", "_stratum"] if c in sampled.columns]).reset_index(drop=True)

    summary["rows_after"] = int(len(sampled))
    summary["positives_after"] = int((sampled[target_col] == 1).sum())
    summary["negatives_after"] = int((sampled[target_col] == 0).sum())
    summary["selected_stratified_negatives"] = int(selected_strat_count)
    summary["selected_hard_negatives"] = int(selected_hard_count)
    summary["negative_to_positive_ratio_after"] = float(summary["negatives_after"] / max(summary["positives_after"], 1))
    summary["stratify_cols_used"] = ",".join(strata_cols)

    report_df = pd.DataFrame([summary])
    return sampled, report_df


def get_model_registry(random_state: int = 42) -> Dict[str, Pipeline]:
    """Return model name -> pipeline registry."""
    return {
        "logistic_regression": _pipeline(
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                solver="liblinear",
                random_state=random_state,
            )
        ),
        "random_forest": _pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "hist_gradient_boosting": _pipeline(
            HistGradientBoostingClassifier(
                random_state=random_state,
            )
        ),
        "svc_rbf": _pipeline(
            SVC(
                kernel="rbf",
                # `probability=False` avoids nested CV inside SVC fit and materially
                # reduces runtime on large datasets; run_benchmark converts decision
                # scores to bounded risk scores for ranking/evaluation.
                probability=False,
                class_weight="balanced",
                cache_size=1000,
                random_state=random_state,
            )
        ),
        "mlp_classifier": _pipeline(
            MLPClassifier(
                max_iter=400,
                random_state=random_state,
                early_stopping=True,
            )
        ),
    }


def get_param_grids(tuning_profile: str = "quick") -> Dict[str, Dict[str, Iterable[Any]]]:
    """Return bounded hyperparameter grids for the benchmark models."""
    quick = {
        "logistic_regression": {
            "model__C": [0.05, 0.2, 1.0],
            "model__penalty": ["l1", "l2"],
        },
        "random_forest": {
            "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 3],
        },
        "hist_gradient_boosting": {
            "model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [31, 63],
            "model__max_depth": [None, 8],
        },
        "svc_rbf": {
            "model__C": [0.5, 1.0, 3.0],
            "model__gamma": ["scale", 0.1],
        },
        "mlp_classifier": {
            "model__hidden_layer_sizes": [(64,), (128, 64)],
            "model__alpha": [1e-4, 1e-3],
        },
    }

    enhanced = {
        "logistic_regression": {
            "model__C": [0.02, 0.05, 0.2, 1.0, 3.0],
            "model__penalty": ["l1", "l2"],
        },
        "random_forest": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3, 5],
            "model__max_features": ["sqrt", 0.5],
        },
        "hist_gradient_boosting": {
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_leaf_nodes": [31, 63, 127],
            "model__max_depth": [None, 8],
            "model__min_samples_leaf": [20, 50],
            "model__l2_regularization": [0.0, 0.1],
        },
        "svc_rbf": {
            "model__C": [0.5, 1.0, 3.0, 10.0],
            "model__gamma": ["scale", 0.1, 0.03],
        },
        "mlp_classifier": {
            "model__hidden_layer_sizes": [(64,), (128, 64), (128, 128)],
            "model__alpha": [1e-4, 1e-3, 1e-2],
        },
    }

    if tuning_profile == "quick":
        return quick
    if tuning_profile == "enhanced":
        return enhanced
    raise ValueError("tuning_profile must be 'quick' or 'enhanced'.")


def _prepare_xy(
    df: pd.DataFrame,
    target_col: str,
    exclude_cols: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    drop_cols = {target_col}
    if exclude_cols is not None:
        drop_cols.update(exclude_cols)
    existing_drop = [col for col in drop_cols if col in df.columns]
    X = df.drop(columns=existing_drop).copy()
    y = df[target_col].astype(int).to_numpy()
    return X, y


def _supports_fit_sample_weight(estimator: Pipeline) -> bool:
    model = estimator.named_steps["model"]
    try:
        sig = inspect.signature(model.fit)
    except (TypeError, ValueError):
        return False
    return "sample_weight" in sig.parameters


def _balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    y_arr = np.asarray(y, dtype=int)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.ones_like(y_arr, dtype=float)
    pos_weight = n_neg / max(n_pos, 1)
    return np.where(y_arr == 1, float(pos_weight), 1.0).astype(float)


def _time_ordered_fit_calibration_split(
    train_df: pd.DataFrame,
    calibration_fraction: float = 0.20,
    min_calibration_rows: int = 400,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split train rows into chronological fit/calibration blocks."""
    if not 0.0 < calibration_fraction < 0.5:
        raise ValueError("calibration_fraction must be in (0, 0.5).")

    n_rows = len(train_df)
    if n_rows < (min_calibration_rows * 2):
        return train_df, pd.DataFrame(columns=train_df.columns)

    cal_rows = max(min_calibration_rows, int(np.floor(n_rows * calibration_fraction)))
    cal_rows = min(cal_rows, n_rows - min_calibration_rows)
    fit_rows = n_rows - cal_rows

    fit_df = train_df.iloc[:fit_rows].copy()
    cal_df = train_df.iloc[fit_rows:].copy()
    return fit_df, cal_df


def _fit_calibrated_candidate(
    base_estimator: Pipeline,
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    exclude_cols: Optional[Iterable[str]],
    method: str,
    fit_sample_weight: Optional[np.ndarray] = None,
) -> Tuple[Any, np.ndarray]:
    """Fit a calibrated model candidate and return estimator + holdout probabilities."""
    X_fit, y_fit = _prepare_xy(fit_df, target_col=target_col, exclude_cols=exclude_cols)
    X_cal, y_cal = _prepare_xy(cal_df, target_col=target_col, exclude_cols=exclude_cols)
    X_test, _ = _prepare_xy(test_df, target_col=target_col, exclude_cols=exclude_cols)

    model_for_cal = clone(base_estimator)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="overflow encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in matmul",
            category=RuntimeWarning,
        )
        fit_kwargs: Dict[str, Any] = {}
        if fit_sample_weight is not None and _supports_fit_sample_weight(model_for_cal):
            fit_kwargs["model__sample_weight"] = fit_sample_weight
        model_for_cal.fit(X_fit, y_fit, **fit_kwargs)

    # Note: sklearn may emit a deprecation warning for cv='prefit' depending on version.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*prefit.*")
        warnings.filterwarnings("ignore", category=UserWarning, message=".*prefit.*")
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="overflow encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in matmul",
            category=RuntimeWarning,
        )
        calibrator = CalibratedClassifierCV(estimator=model_for_cal, cv="prefit", method=method)
        calibrator.fit(X_cal, y_cal)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="overflow encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in matmul",
            category=RuntimeWarning,
        )
        y_prob = _probability_scores(calibrator, X_test)
    return calibrator, y_prob


def run_benchmark(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    id_col: str,
    reference_positive_rate: Optional[float] = None,
    exclude_cols: Optional[Iterable[str]] = None,
    model_names: Optional[Iterable[str]] = None,
    random_state: int = 42,
    tuning_profile: str = "quick",
    n_splits: int = 5,
    n_jobs: int = 1,
    precision_floor: float = 0.80,
    apply_probability_calibration: bool = True,
    calibration_methods: Optional[Iterable[str]] = None,
    calibration_fraction: float = 0.20,
    min_calibration_rows: int = 400,
    calibration_pr_auc_tolerance: float = 0.01,
    max_train_rows_for_slow_models: Optional[int] = 4000,
    slow_model_names: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, BenchmarkArtifacts]]:
    """Train/tune benchmark models and evaluate on a chronological holdout set."""
    registry = get_model_registry(random_state=random_state)
    grids = get_param_grids(tuning_profile=tuning_profile)
    if model_names is not None:
        selected = [name for name in model_names if name in registry]
        if not selected:
            raise ValueError(
                f"No valid model names provided. Available models: {sorted(registry.keys())}"
            )
        registry = {name: registry[name] for name in selected}
        grids = {name: grids.get(name, {}) for name in selected}

    X_test, y_test = _prepare_xy(test_df, target_col=target_col, exclude_cols=exclude_cols)
    run_ids_test = test_df[id_col].astype(str).values if id_col in test_df.columns else np.arange(len(test_df))

    slow_models = set(slow_model_names or {"svc_rbf", "mlp_classifier"})
    rows: list[Dict[str, Any]] = []
    artifacts: Dict[str, BenchmarkArtifacts] = {}

    for model_name, base_estimator in registry.items():
        model_train_df = train_df
        if (
            max_train_rows_for_slow_models is not None
            and model_name in slow_models
            and len(train_df) > max_train_rows_for_slow_models
        ):
            # Keep the newest training window for expensive models to preserve
            # chronology while bounding runtime.
            model_train_df = train_df.tail(max_train_rows_for_slow_models).copy()

        X_train, y_train = _prepare_xy(
            model_train_df,
            target_col=target_col,
            exclude_cols=exclude_cols,
        )
        effective_n_splits = min(n_splits, len(model_train_df) - 1)
        if effective_n_splits < 2:
            raise ValueError(
                f"Not enough training rows ({len(model_train_df)}) for TimeSeriesSplit on model '{model_name}'."
            )
        tscv = TimeSeriesSplit(n_splits=effective_n_splits)

        model = clone(base_estimator)
        grid = grids.get(model_name, {})

        search = GridSearchCV(
            estimator=model,
            param_grid=grid,
            scoring="average_precision",
            cv=tscv,
            n_jobs=n_jobs,
            refit=True,
        )
        fit_kwargs: Dict[str, Any] = {}
        # Extra class-balance weighting for models that support sample_weight and
        # do not already use explicit class_weight in constructor.
        if model_name in {"hist_gradient_boosting"} and _supports_fit_sample_weight(model):
            fit_kwargs["model__sample_weight"] = _balanced_sample_weights(y_train)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in matmul",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="overflow encountered in matmul",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in matmul",
                category=RuntimeWarning,
            )
            search.fit(X_train, y_train, **fit_kwargs)
        best_estimator: Pipeline = search.best_estimator_

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in matmul",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="overflow encountered in matmul",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in matmul",
                category=RuntimeWarning,
            )
            y_prob_uncal = _probability_scores(best_estimator, X_test)
        metric_uncal = _binary_metrics(y_test, y_prob_uncal, threshold=0.5)

        selected_estimator: Any = best_estimator
        selected_method = "none"
        selected_prob = y_prob_uncal
        selected_metric = metric_uncal

        if apply_probability_calibration:
            methods = list(calibration_methods or ("sigmoid", "isotonic"))
            fit_df, cal_df = _time_ordered_fit_calibration_split(
                model_train_df,
                calibration_fraction=calibration_fraction,
                min_calibration_rows=min_calibration_rows,
            )
            can_calibrate = (
                not cal_df.empty
                and fit_df[target_col].nunique() >= 2
                and cal_df[target_col].nunique() >= 2
            )
            if can_calibrate:
                # Isotonic can overfit badly when calibration positives are scarce.
                cal_pos = int(cal_df[target_col].sum())
                if cal_pos < 50 and "isotonic" in methods:
                    methods = [m for m in methods if m != "isotonic"]
                    if not methods:
                        methods = ["sigmoid"]
                for method in methods:
                    try:
                        estimator_cal, y_prob_cal = _fit_calibrated_candidate(
                            base_estimator=best_estimator,
                            fit_df=fit_df,
                            cal_df=cal_df,
                            test_df=test_df,
                            target_col=target_col,
                            exclude_cols=exclude_cols,
                            method=method,
                            fit_sample_weight=_balanced_sample_weights(
                                _prepare_xy(fit_df, target_col=target_col, exclude_cols=exclude_cols)[1]
                            ) if model_name in {"hist_gradient_boosting"} else None,
                        )
                        metric_cal = _binary_metrics(y_test, y_prob_cal, threshold=0.5)

                        # Guardrail: do not accept heavily worse ranking quality just for calibration.
                        pr_auc_drop = metric_uncal["pr_auc"] - metric_cal["pr_auc"]
                        pr_ok = pr_auc_drop <= calibration_pr_auc_tolerance
                        brier_better = metric_cal["brier_score"] < selected_metric["brier_score"]
                        tie_brier = np.isclose(metric_cal["brier_score"], selected_metric["brier_score"])
                        roc_better = metric_cal["roc_auc"] > selected_metric["roc_auc"]

                        if pr_ok and (brier_better or (tie_brier and roc_better)):
                            selected_estimator = estimator_cal
                            selected_method = method
                            selected_prob = y_prob_cal
                            selected_metric = metric_cal
                    except Exception:
                        # Keep benchmark robust if calibration fails for a specific model/method.
                        continue

        recall_floor, threshold_floor = _recall_at_precision_floor(
            y_true=y_test,
            y_prob=selected_prob,
            precision_floor=precision_floor,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in matmul",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="overflow encountered in matmul",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in matmul",
                category=RuntimeWarning,
            )
            y_prob_train_selected = _probability_scores(selected_estimator, X_train)
        operational_threshold, operational_alert_rate = _operational_threshold_from_train(
            y_train=y_train,
            y_prob_train=y_prob_train_selected,
            reference_prevalence=reference_positive_rate,
        )
        y_pred = (selected_prob >= operational_threshold).astype(int)
        metric_operational = _binary_metrics(y_test, selected_prob, threshold=operational_threshold)
        preds_df = pd.DataFrame(
            {
                id_col: run_ids_test,
                "y_true": y_test,
                "y_prob": selected_prob,
                "y_prob_uncalibrated": y_prob_uncal,
                "y_pred": y_pred,
                "model_name": model_name,
            }
        ).sort_values("y_prob", ascending=False)

        rows.append(
            {
                "model_name": model_name,
                "cv_pr_auc_mean": float(search.best_score_),
                "holdout_pr_auc": selected_metric["pr_auc"],
                "holdout_roc_auc": selected_metric["roc_auc"],
                "holdout_accuracy": metric_operational["accuracy"],
                "holdout_f1": metric_operational["f1"],
                "holdout_recall": metric_operational["recall"],
                "holdout_precision": metric_operational["precision"],
                "holdout_balanced_accuracy": metric_operational["balanced_accuracy"],
                "holdout_brier_score": selected_metric["brier_score"],
                "holdout_pr_auc_uncalibrated": metric_uncal["pr_auc"],
                "holdout_brier_uncalibrated": metric_uncal["brier_score"],
                "probability_calibration_method": selected_method,
                "holdout_recall_at_precision_0_80": recall_floor,
                "threshold_at_precision_0_80": threshold_floor,
                "operational_threshold": operational_threshold,
                "operational_target_alert_rate": operational_alert_rate,
                "train_rows_used": int(len(model_train_df)),
                "cv_n_splits_used": int(effective_n_splits),
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )

        artifacts[model_name] = BenchmarkArtifacts(
            model_name=model_name,
            estimator=selected_estimator,
            best_params=search.best_params_,
            y_prob=selected_prob,
            y_pred=y_pred,
            threshold_at_precision_floor=threshold_floor,
            recall_at_precision_floor=recall_floor,
            calibration_method=selected_method,
            predictions_df=preds_df,
        )

    leaderboard = pd.DataFrame(rows).sort_values(
        by=[
            "holdout_pr_auc",
            "holdout_roc_auc",
            "holdout_recall_at_precision_0_80",
        ],
        ascending=False,
    ).reset_index(drop=True)
    return leaderboard, artifacts


def select_champion(leaderboard_df: pd.DataFrame) -> Dict[str, Any]:
    """Deterministically select champion model by fixed tie-break rules."""
    required = [
        "model_name",
        "holdout_pr_auc",
        "holdout_roc_auc",
        "holdout_recall_at_precision_0_80",
    ]
    missing = sorted(set(required) - set(leaderboard_df.columns))
    if missing:
        raise ValueError(f"leaderboard missing required columns: {missing}")

    ordered = leaderboard_df.sort_values(
        by=[
            "holdout_pr_auc",
            "holdout_roc_auc",
            "holdout_recall_at_precision_0_80",
            "model_name",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    champion = ordered.iloc[0].to_dict()
    return champion
