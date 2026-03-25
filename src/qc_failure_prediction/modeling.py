from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import ID_COLUMN, TARGET_COLUMN, build_model_table, summarize_run_features


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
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
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def _binary_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _save_roc_curve(y_true: pd.Series, y_prob: np.ndarray, figure_path: Path, title: str) -> None:
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=140)
    plt.close(fig)


def _write_results_markdown(path: Path, results: dict[str, Any]) -> None:
    logistic = results["logistic_regression"]
    anomaly = results["anomaly_detection"]
    early = results["early_warning"]["best"]

    text = f"""# Model Results Summary

## Regularized Logistic Regression (test split)
- ROC-AUC: {logistic["roc_auc"]:.3f}
- Accuracy: {logistic["accuracy"]:.3f}
- Precision: {logistic["precision"]:.3f}
- Recall: {logistic["recall"]:.3f}
- F1-score: {logistic["f1_score"]:.3f}
- Best hyperparameters: `{logistic["best_hyperparameters"]}`

## Early Warning Performance
- Best early fraction: {early["fraction"]:.2f}
- Best ROC-AUC: {early["roc_auc"]:.3f}

## Isolation Forest Anomaly Layer
- ROC-AUC: {anomaly["roc_auc"]:.3f}
- Precision: {anomaly["precision"]:.3f}
- Recall: {anomaly["recall"]:.3f}
"""
    path.write_text(text, encoding="utf-8")


def run_capstone_pipeline(
    metadata_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    output_dir: Path,
    random_state: int = 42,
    early_fractions: Optional[List[float]] = None,
) -> dict[str, Any]:
    if early_fractions is None:
        early_fractions = [0.25, 0.5, 0.75, 1.0]

    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    artifacts_dir = output_dir / "artifacts"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    full_table = build_model_table(metadata_df, sensor_df, early_fraction=1.0)
    y_full = full_table[TARGET_COLUMN].astype(int)
    run_ids = full_table[ID_COLUMN]

    train_ids, test_ids = train_test_split(
        run_ids,
        test_size=0.25,
        random_state=random_state,
        stratify=y_full,
    )
    train_id_set = set(train_ids.tolist())
    test_id_set = set(test_ids.tolist())

    train_full = full_table[full_table[ID_COLUMN].isin(train_id_set)].copy()
    test_full = full_table[full_table[ID_COLUMN].isin(test_id_set)].copy()

    X_train = train_full.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y_train = train_full[TARGET_COLUMN].astype(int)
    X_test = test_full.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y_test = test_full[TARGET_COLUMN].astype(int)

    preprocessor, numeric_cols, categorical_cols = _build_preprocessor(X_train)
    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )
    param_grid = {
        "model__penalty": ["l1", "l2"],
        "model__C": [0.1, 1.0, 5.0],
    }
    search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model: Pipeline = search.best_estimator_
    y_prob = best_model.predict_proba(X_test)[:, 1]
    logistic_metrics = _binary_metrics(y_test, y_prob)
    logistic_metrics["best_hyperparameters"] = {
        "penalty": search.best_params_["model__penalty"],
        "C": float(search.best_params_["model__C"]),
    }
    logistic_metrics["feature_counts"] = {
        "numeric": len(numeric_cols),
        "categorical": len(categorical_cols),
    }

    joblib.dump(best_model, artifacts_dir / "logistic_model.joblib")
    _save_roc_curve(
        y_true=y_test,
        y_prob=y_prob,
        figure_path=figures_dir / "logistic_roc_curve.png",
        title="Logistic Regression ROC Curve (Test Set)",
    )

    predictions_df = pd.DataFrame(
        {
            ID_COLUMN: test_full[ID_COLUMN].values,
            "y_true": y_test.values,
            "failure_probability": y_prob,
            "y_pred": (y_prob >= 0.5).astype(int),
        }
    ).sort_values("failure_probability", ascending=False)
    predictions_df.to_csv(reports_dir / "test_predictions.csv", index=False)

    run_features = summarize_run_features(sensor_df, early_fraction=1.0)
    cluster_base = run_features.merge(
        metadata_df[[ID_COLUMN, TARGET_COLUMN]],
        on=ID_COLUMN,
        how="inner",
    )
    X_cluster = cluster_base.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    scaled_cluster = StandardScaler().fit_transform(X_cluster)

    pca = PCA(n_components=2, random_state=random_state)
    pca_points = pca.fit_transform(scaled_cluster)
    kmeans = KMeans(n_clusters=3, random_state=random_state, n_init=20)
    clusters = kmeans.fit_predict(pca_points)

    cluster_df = pd.DataFrame(
        {
            ID_COLUMN: cluster_base[ID_COLUMN].values,
            "pc1": pca_points[:, 0],
            "pc2": pca_points[:, 1],
            "cluster": clusters,
            TARGET_COLUMN: cluster_base[TARGET_COLUMN].values,
        }
    )
    cluster_df.to_csv(reports_dir / "pca_cluster_assignments.csv", index=False)
    cluster_rates = (
        cluster_df.groupby("cluster")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .rename(columns={"mean": "failure_rate"})
        .reset_index()
    )
    cluster_rates.to_csv(reports_dir / "cluster_failure_rates.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.cm.get_cmap("Set2", 3)
    for cluster_id in sorted(cluster_df["cluster"].unique()):
        subset = cluster_df[cluster_df["cluster"] == cluster_id]
        ax.scatter(
            subset["pc1"],
            subset["pc2"],
            s=25,
            alpha=0.75,
            color=cmap(cluster_id),
            label=f"Cluster {cluster_id}",
        )
    failed = cluster_df[cluster_df[TARGET_COLUMN] == 1]
    ax.scatter(
        failed["pc1"],
        failed["pc2"],
        s=14,
        c="black",
        alpha=0.4,
        marker="x",
        label="QC Fail",
    )
    ax.set_title("PCA Projection with K-Means Clusters")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_clusters.png", dpi=140)
    plt.close(fig)

    best_penalty = search.best_params_["model__penalty"]
    best_c = float(search.best_params_["model__C"])
    early_rows: list[dict[str, Any]] = []

    for fraction in early_fractions:
        table_fraction = build_model_table(metadata_df, sensor_df, early_fraction=fraction)
        train_fraction = table_fraction[table_fraction[ID_COLUMN].isin(train_id_set)].copy()
        test_fraction = table_fraction[table_fraction[ID_COLUMN].isin(test_id_set)].copy()

        X_train_f = train_fraction.drop(columns=[TARGET_COLUMN, ID_COLUMN])
        y_train_f = train_fraction[TARGET_COLUMN].astype(int)
        X_test_f = test_fraction.drop(columns=[TARGET_COLUMN, ID_COLUMN])
        y_test_f = test_fraction[TARGET_COLUMN].astype(int)

        pre_f, _, _ = _build_preprocessor(X_train_f)
        model_f = Pipeline(
            steps=[
                ("preprocessor", pre_f),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        solver="liblinear",
                        penalty=best_penalty,
                        C=best_c,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        model_f.fit(X_train_f, y_train_f)
        prob_f = model_f.predict_proba(X_test_f)[:, 1]

        early_rows.append(
            {
                "fraction": float(fraction),
                "roc_auc": float(roc_auc_score(y_test_f, prob_f)),
                "precision": float(
                    precision_score(y_test_f, (prob_f >= 0.5).astype(int), zero_division=0)
                ),
                "recall": float(recall_score(y_test_f, (prob_f >= 0.5).astype(int), zero_division=0)),
                "f1_score": float(f1_score(y_test_f, (prob_f >= 0.5).astype(int), zero_division=0)),
            }
        )

    early_df = pd.DataFrame(early_rows).sort_values("fraction")
    early_df.to_csv(reports_dir / "early_warning_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(early_df["fraction"], early_df["roc_auc"], marker="o", linewidth=2)
    ax.set_title("Early-Warning ROC-AUC by Run Fraction")
    ax.set_xlabel("Fraction of Run Observed")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "early_warning_roc_auc.png", dpi=140)
    plt.close(fig)

    half_table = build_model_table(metadata_df, sensor_df, early_fraction=0.5)
    train_half = half_table[half_table[ID_COLUMN].isin(train_id_set)].copy()
    test_half = half_table[half_table[ID_COLUMN].isin(test_id_set)].copy()

    X_train_half = train_half.drop(columns=[ID_COLUMN, TARGET_COLUMN]).select_dtypes(include=[np.number])
    y_train_half = train_half[TARGET_COLUMN].astype(int)
    X_test_half = test_half.drop(columns=[ID_COLUMN, TARGET_COLUMN]).select_dtypes(include=[np.number])
    y_test_half = test_half[TARGET_COLUMN].astype(int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_half)
    X_test_scaled = scaler.transform(X_test_half)

    train_pass_mask = y_train_half == 0
    iso = IsolationForest(
        n_estimators=250,
        contamination=0.12,
        random_state=random_state,
    )
    iso.fit(X_train_scaled[train_pass_mask.values])

    train_scores = -iso.decision_function(X_train_scaled[train_pass_mask.values])
    test_scores = -iso.decision_function(X_test_scaled)
    threshold = float(np.quantile(train_scores, 0.95))
    test_pred = (test_scores >= threshold).astype(int)

    anomaly_metrics = {
        "roc_auc": float(roc_auc_score(y_test_half, test_scores)),
        "precision": float(precision_score(y_test_half, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test_half, test_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test_half, test_pred, zero_division=0)),
        "threshold": threshold,
    }
    pd.DataFrame(
        {
            ID_COLUMN: test_half[ID_COLUMN].values,
            "y_true": y_test_half.values,
            "anomaly_score": test_scores,
            "anomaly_flag": test_pred,
        }
    ).sort_values("anomaly_score", ascending=False).to_csv(
        reports_dir / "anomaly_scores.csv",
        index=False,
    )

    early_best_row = early_df.sort_values("roc_auc", ascending=False).iloc[0]
    results = {
        "logistic_regression": logistic_metrics,
        "early_warning": {
            "rows": early_rows,
            "best": {
                "fraction": float(early_best_row["fraction"]),
                "roc_auc": float(early_best_row["roc_auc"]),
            },
        },
        "anomaly_detection": anomaly_metrics,
        "artifacts": {
            "model_path": str(artifacts_dir / "logistic_model.joblib"),
            "predictions_path": str(reports_dir / "test_predictions.csv"),
        },
    }

    _write_json(reports_dir / "summary_metrics.json", results)
    _write_results_markdown(reports_dir / "results_summary.md", results)
    return results
