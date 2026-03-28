from __future__ import annotations

from typing import Iterable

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
CONTINUOUS_SENSOR_COLUMNS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "pressure",
    "flow_rate",
    "agitation_speed",
    "vibration",
]
EVENT_SENSOR_COLUMNS = ["calibration_flag", "alarm_code"]


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return 0.0
    x_centered = x - np.mean(x)
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x_centered, y - np.mean(y)) / denom)


def _mad(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    med = np.nanmedian(arr)
    return float(np.nanmedian(np.abs(arr - med)))


def _late_phase_delta(values: np.ndarray, fraction: float = 0.25) -> float:
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n < 4:
        return 0.0
    window = max(2, int(np.ceil(n * fraction)))
    early = float(np.nanmean(arr[:window]))
    late = float(np.nanmean(arr[-window:]))
    return late - early


def _validate_sensor_columns(sensor_df: pd.DataFrame, required_cols: Iterable[str]) -> None:
    missing = sorted(set(required_cols) - set(sensor_df.columns))
    if missing:
        raise ValueError(f"sensor_df missing required columns: {missing}")


def build_run_features(sensor_df: pd.DataFrame, early_fraction: float = 1.0) -> pd.DataFrame:
    """Build run-level feature table from telemetry for a given observation fraction."""
    if not 0 < early_fraction <= 1:
        raise ValueError("early_fraction must be in (0, 1].")

    required = [ID_COLUMN, "time_idx", *SENSOR_COLUMNS]
    _validate_sensor_columns(sensor_df, required)

    df = sensor_df.copy()
    df = df.sort_values([ID_COLUMN, "time_idx"]).reset_index(drop=True)

    run_max_time = df.groupby(ID_COLUMN)["time_idx"].transform("max")
    cutoff = run_max_time * early_fraction
    df = df[df["time_idx"] <= cutoff].copy()

    grouped = df.groupby(ID_COLUMN, sort=False)
    aggregates = grouped[SENSOR_COLUMNS].agg(["mean", "std", "min", "max", "first", "last", "median"])
    aggregates.columns = [f"{col}_{stat}" for col, stat in aggregates.columns]
    aggregates = aggregates.fillna(0.0)

    for sensor in SENSOR_COLUMNS:
        aggregates[f"{sensor}_delta"] = (
            aggregates[f"{sensor}_last"] - aggregates[f"{sensor}_first"]
        )
        slopes = grouped[["time_idx", sensor]].apply(
            lambda g: _linear_slope(
                g["time_idx"].to_numpy(dtype=float),
                g[sensor].to_numpy(dtype=float),
            )
        )
        aggregates[f"{sensor}_slope"] = slopes

    # Robust stats for continuous sensors.
    q25 = grouped[CONTINUOUS_SENSOR_COLUMNS].quantile(0.25)
    q75 = grouped[CONTINUOUS_SENSOR_COLUMNS].quantile(0.75)
    iqr_df = (q75 - q25).rename(columns=lambda c: f"{c}_iqr")
    aggregates = aggregates.join(iqr_df, how="left")

    for sensor in CONTINUOUS_SENSOR_COLUMNS:
        mad_series = grouped[sensor].apply(lambda s: _mad(s.to_numpy(dtype=float)))
        aggregates[f"{sensor}_mad"] = mad_series

    # Event and late-phase features for early warning sensitivity.
    for sensor in EVENT_SENSOR_COLUMNS:
        aggregates[f"{sensor}_event_rate"] = grouped[sensor].mean()
        aggregates[f"{sensor}_event_count"] = grouped[sensor].sum()

    for sensor in CONTINUOUS_SENSOR_COLUMNS:
        late_delta_series = grouped[sensor].apply(
            lambda s: _late_phase_delta(s.to_numpy(dtype=float), fraction=0.25)
        )
        aggregates[f"{sensor}_late_phase_delta"] = late_delta_series

    aggregates = aggregates.fillna(0.0).reset_index()
    aggregates["observation_fraction"] = float(early_fraction)
    return aggregates


def assemble_model_table(
    metadata_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    early_fraction: float = 1.0,
) -> pd.DataFrame:
    """Merge cleaned metadata with engineered run features."""
    if ID_COLUMN not in metadata_df.columns:
        raise ValueError(f"metadata_df must include '{ID_COLUMN}'.")
    if TARGET_COLUMN not in metadata_df.columns:
        raise ValueError(f"metadata_df must include '{TARGET_COLUMN}'.")

    feature_df = build_run_features(sensor_df=sensor_df, early_fraction=early_fraction)
    merged = metadata_df.merge(feature_df, on=ID_COLUMN, how="inner")

    if "run_start_time" in merged.columns:
        merged = merged.sort_values("run_start_time").reset_index(drop=True)
    return merged

