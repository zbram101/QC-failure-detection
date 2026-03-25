from __future__ import annotations

import numpy as np
import pandas as pd

ID_COLUMN = "run_id"
TARGET_COLUMN = "qc_fail"
SENSOR_COLUMNS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "pressure",
    "flow_rate",
    "agitation_speed",
    "vibration",
    "calibration_flag",
    "alarm_code",
]


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return 0.0
    x_centered = x - np.mean(x)
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x_centered, y - np.mean(y)) / denom)


def summarize_run_features(sensor_df: pd.DataFrame, early_fraction: float = 1.0) -> pd.DataFrame:
    """Summarize time-series signals into run-level engineered features."""
    if not 0 < early_fraction <= 1:
        raise ValueError("early_fraction must be within (0, 1].")

    required = {ID_COLUMN, "time_idx", *SENSOR_COLUMNS}
    missing = sorted(required - set(sensor_df.columns))
    if missing:
        raise ValueError(f"sensor_df missing required columns: {missing}")

    df = sensor_df.copy()
    run_max_time = df.groupby(ID_COLUMN)["time_idx"].transform("max")
    cutoff = run_max_time * early_fraction
    df = df[df["time_idx"] <= cutoff].copy()

    grouped = df.groupby(ID_COLUMN, sort=False)
    aggregates = grouped[SENSOR_COLUMNS].agg(["mean", "std", "min", "max", "first", "last"])
    aggregates.columns = [f"{col}_{stat}" for col, stat in aggregates.columns]
    aggregates = aggregates.fillna(0.0)

    for sensor in SENSOR_COLUMNS:
        aggregates[f"{sensor}_delta"] = (
            aggregates[f"{sensor}_last"] - aggregates[f"{sensor}_first"]
        )
        slopes = grouped.apply(
            lambda g: _linear_slope(
                g["time_idx"].to_numpy(dtype=float),
                g[sensor].to_numpy(dtype=float),
            )
        )
        aggregates[f"{sensor}_slope"] = slopes

    aggregates = aggregates.reset_index()
    return aggregates


def build_model_table(
    metadata_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    early_fraction: float = 1.0,
) -> pd.DataFrame:
    """Merge metadata and engineered sensor features for supervised learning."""
    if ID_COLUMN not in metadata_df.columns:
        raise ValueError(f"metadata_df must include '{ID_COLUMN}'.")
    if TARGET_COLUMN not in metadata_df.columns:
        raise ValueError(f"metadata_df must include '{TARGET_COLUMN}'.")

    run_features = summarize_run_features(sensor_df, early_fraction=early_fraction)
    merged = metadata_df.merge(run_features, on=ID_COLUMN, how="inner")
    return merged

