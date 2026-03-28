from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd

ID_COLUMN = "run_id"
TARGET_COLUMN = "qc_fail"
TIME_START_COLUMN = "run_start_time"
TIME_END_COLUMN = "run_end_time"

METADATA_REQUIRED_COLUMNS = [
    ID_COLUMN,
    TIME_START_COLUMN,
    TIME_END_COLUMN,
    TARGET_COLUMN,
]

SENSOR_REQUIRED_COLUMNS = [
    ID_COLUMN,
    "time_idx",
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

# Robust cleaning knobs (kept conservative to avoid removing true process behavior).
METADATA_IQR_CLIP_K = 3.5
SENSOR_IQR_CLIP_K = 4.0
SENSOR_WINSOR_LOWER_Q = 0.005
SENSOR_WINSOR_UPPER_Q = 0.995
SENSOR_HAMPEL_K = 4.0
SENSOR_ROLLING_MEDIAN_WINDOW = 3


def load_raw_data(metadata_path: str, sensor_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw metadata and sensor CSV files."""
    metadata_df = pd.read_csv(metadata_path)
    sensor_df = pd.read_csv(sensor_path)
    return metadata_df, sensor_df


def _missing_columns(df: pd.DataFrame, required_cols: Iterable[str]) -> list[str]:
    required_set = set(required_cols)
    return sorted(required_set - set(df.columns))


def validate_schema(metadata_df: pd.DataFrame, sensor_df: pd.DataFrame) -> None:
    """Validate required schema and binary target constraints."""
    metadata_missing = _missing_columns(metadata_df, METADATA_REQUIRED_COLUMNS)
    sensor_missing = _missing_columns(sensor_df, SENSOR_REQUIRED_COLUMNS)

    errors: list[str] = []
    if metadata_missing:
        errors.append(f"metadata missing required columns: {metadata_missing}")
    if sensor_missing:
        errors.append(f"sensor missing required columns: {sensor_missing}")

    if TARGET_COLUMN in metadata_df.columns:
        target_values = pd.to_numeric(metadata_df[TARGET_COLUMN], errors="coerce").dropna().unique()
        if len(target_values) > 0 and not set(np.unique(target_values)).issubset({0, 1}):
            errors.append(
                f"target '{TARGET_COLUMN}' must be binary (0/1). "
                f"Found values: {sorted(set(target_values.tolist()))}"
            )

    if errors:
        raise ValueError("; ".join(errors))


def _mode_or_unknown(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "UNKNOWN"
    mode = non_null.mode(dropna=True)
    if mode.empty:
        return "UNKNOWN"
    return str(mode.iloc[0])


def _iqr_bounds(series: pd.Series, k: float) -> tuple[float, float]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0:
        med = float(series.median())
        return med, med
    return q1 - k * iqr, q3 + k * iqr


def _hampel_clip(group: pd.Series, k: float = SENSOR_HAMPEL_K) -> pd.Series:
    """Clip within-run spikes using median +/- k * 1.4826 * MAD."""
    arr = pd.to_numeric(group, errors="coerce")
    med = float(arr.median())
    mad = float((arr - med).abs().median())
    if not np.isfinite(mad) or mad == 0.0:
        return arr
    scale = 1.4826 * mad
    lower = med - k * scale
    upper = med + k * scale
    return arr.clip(lower=lower, upper=upper)


def clean_metadata(metadata_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize run metadata."""
    df = metadata_df.copy()
    df = df.dropna(subset=[ID_COLUMN]).copy()
    df[ID_COLUMN] = df[ID_COLUMN].astype(str).str.strip()
    df = df[df[ID_COLUMN] != ""].copy()

    for col in [TIME_START_COLUMN, TIME_END_COLUMN]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    numeric_cols = []
    for col in df.columns:
        if col in [ID_COLUMN, TARGET_COLUMN, TIME_START_COLUMN, TIME_END_COLUMN]:
            continue
        if df[col].dtype.kind in "biufc":
            numeric_cols.append(col)
        elif col in {
            "maintenance_days_since",
            "ambient_temp",
            "ambient_humidity",
            "setpoint_temperature",
            "setpoint_ph",
        }:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            numeric_cols.append(col)

    categorical_cols = []
    for col in df.columns:
        if col in [ID_COLUMN, TARGET_COLUMN, TIME_START_COLUMN, TIME_END_COLUMN]:
            continue
        if col not in numeric_cols:
            categorical_cols.append(col)

    for col in numeric_cols:
        median_val = df[col].median()
        if pd.isna(median_val):
            median_val = 0.0
        df[col] = df[col].fillna(median_val)

    # Robust outlier clipping for numeric metadata columns.
    for col in numeric_cols:
        lower, upper = _iqr_bounds(df[col], k=METADATA_IQR_CLIP_K)
        if np.isfinite(lower) and np.isfinite(upper) and lower < upper:
            df[col] = df[col].clip(lower=lower, upper=upper)

    for col in categorical_cols:
        fill_value = _mode_or_unknown(df[col])
        df[col] = df[col].fillna(fill_value).astype(str).replace({"": "UNKNOWN"})

    df = df.dropna(subset=[TIME_START_COLUMN, TIME_END_COLUMN, TARGET_COLUMN]).copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    df = df[df[TARGET_COLUMN].isin([0, 1])].copy()

    # Keep the latest record for duplicated run IDs.
    df = df.sort_values([ID_COLUMN, TIME_START_COLUMN, TIME_END_COLUMN]).drop_duplicates(
        subset=[ID_COLUMN],
        keep="last",
    )
    df = df.sort_values(TIME_START_COLUMN).reset_index(drop=True)
    return df


def clean_sensor(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """Clean sensor telemetry, impute gaps, and winsorize continuous variables."""
    df = sensor_df.copy()
    df = df.dropna(subset=[ID_COLUMN]).copy()
    df[ID_COLUMN] = df[ID_COLUMN].astype(str).str.strip()
    df = df[df[ID_COLUMN] != ""].copy()

    df["time_idx"] = pd.to_numeric(df["time_idx"], errors="coerce")
    df = df.dropna(subset=["time_idx"]).copy()
    df["time_idx"] = df["time_idx"].astype(int)

    for col in CONTINUOUS_SENSOR_COLUMNS + EVENT_SENSOR_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before_dedup = len(df)
    df = (
        df.sort_values([ID_COLUMN, "time_idx"])
        .drop_duplicates(subset=[ID_COLUMN, "time_idx"], keep="last")
        .reset_index(drop=True)
    )
    _ = before_dedup  # used for parity with report calculations

    numeric_cols = CONTINUOUS_SENSOR_COLUMNS + EVENT_SENSOR_COLUMNS

    df[numeric_cols] = (
        df.groupby(ID_COLUMN, sort=False)[numeric_cols]
        .transform(lambda g: g.ffill())
        .copy()
    )

    run_medians = df.groupby(ID_COLUMN, sort=False)[numeric_cols].transform("median")
    df[numeric_cols] = df[numeric_cols].fillna(run_medians)

    global_medians = df[numeric_cols].median(numeric_only=True)
    for col in numeric_cols:
        fill_value = global_medians.get(col, 0.0)
        if pd.isna(fill_value):
            fill_value = 0.0
        df[col] = df[col].fillna(fill_value)

    # Run-wise robust clipping (Hampel filter) then light smoothing.
    for col in CONTINUOUS_SENSOR_COLUMNS:
        df[col] = df.groupby(ID_COLUMN, sort=False)[col].transform(_hampel_clip)
        df[col] = (
            df.groupby(ID_COLUMN, sort=False)[col]
            .transform(
                lambda s: s.rolling(
                    window=SENSOR_ROLLING_MEDIAN_WINDOW,
                    min_periods=1,
                    center=True,
                ).median()
            )
            .astype(float)
        )

    # Global winsorization + IQR clipping for residual extremes.
    for col in CONTINUOUS_SENSOR_COLUMNS:
        lower = float(df[col].quantile(SENSOR_WINSOR_LOWER_Q))
        upper = float(df[col].quantile(SENSOR_WINSOR_UPPER_Q))
        if np.isfinite(lower) and np.isfinite(upper) and lower < upper:
            df[col] = df[col].clip(lower=lower, upper=upper)
        iqr_lower, iqr_upper = _iqr_bounds(df[col], k=SENSOR_IQR_CLIP_K)
        if np.isfinite(iqr_lower) and np.isfinite(iqr_upper) and iqr_lower < iqr_upper:
            df[col] = df[col].clip(lower=iqr_lower, upper=iqr_upper)

    for col in EVENT_SENSOR_COLUMNS:
        df[col] = df[col].round().clip(lower=0, upper=1).astype(int)

    df = df.sort_values([ID_COLUMN, "time_idx"]).reset_index(drop=True)
    return df


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def build_data_quality_report(
    raw_metadata_df: pd.DataFrame,
    clean_metadata_df: pd.DataFrame,
    raw_sensor_df: pd.DataFrame,
    clean_sensor_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a long-form data quality report for notebook and CSV export."""
    rows: list[Dict[str, Any]] = []

    def add(section: str, metric: str, value: Any, column: str = "") -> None:
        rows.append(
            {
                "section": section,
                "metric": metric,
                "column": column,
                "value": value,
            }
        )

    add("metadata", "raw_row_count", len(raw_metadata_df))
    add("metadata", "clean_row_count", len(clean_metadata_df))
    add("metadata", "raw_unique_runs", raw_metadata_df[ID_COLUMN].nunique())
    add("metadata", "clean_unique_runs", clean_metadata_df[ID_COLUMN].nunique())
    add(
        "metadata",
        "rows_removed",
        int(len(raw_metadata_df) - len(clean_metadata_df)),
    )

    for col in raw_metadata_df.columns:
        raw_missing = int(raw_metadata_df[col].isna().sum())
        clean_missing = int(clean_metadata_df[col].isna().sum()) if col in clean_metadata_df.columns else -1
        add("metadata_missing", "raw_missing_count", raw_missing, column=col)
        add(
            "metadata_missing",
            "raw_missing_rate",
            _safe_ratio(raw_missing, len(raw_metadata_df)),
            column=col,
        )
        if clean_missing >= 0:
            add("metadata_missing", "clean_missing_count", clean_missing, column=col)

    add("sensor", "raw_row_count", len(raw_sensor_df))
    add("sensor", "clean_row_count", len(clean_sensor_df))
    raw_dup = int(raw_sensor_df.duplicated(subset=[ID_COLUMN, "time_idx"]).sum())
    clean_dup = int(clean_sensor_df.duplicated(subset=[ID_COLUMN, "time_idx"]).sum())
    add("sensor", "raw_duplicate_run_time_pairs", raw_dup)
    add("sensor", "clean_duplicate_run_time_pairs", clean_dup)
    add("sensor", "rows_removed", int(len(raw_sensor_df) - len(clean_sensor_df)))

    for col in raw_sensor_df.columns:
        raw_missing = int(raw_sensor_df[col].isna().sum())
        clean_missing = int(clean_sensor_df[col].isna().sum()) if col in clean_sensor_df.columns else -1
        add("sensor_missing", "raw_missing_count", raw_missing, column=col)
        add("sensor_missing", "raw_missing_rate", _safe_ratio(raw_missing, len(raw_sensor_df)), column=col)
        if clean_missing >= 0:
            add("sensor_missing", "clean_missing_count", clean_missing, column=col)

    # Post-clean outlier pressure summary for continuous signals.
    for col in CONTINUOUS_SENSOR_COLUMNS:
        if col not in clean_sensor_df.columns:
            continue
        lo, hi = _iqr_bounds(clean_sensor_df[col], k=SENSOR_IQR_CLIP_K)
        outlier_rate = float(((clean_sensor_df[col] < lo) | (clean_sensor_df[col] > hi)).mean())
        add("sensor_outlier", "post_clean_iqr_outlier_rate", outlier_rate, column=col)

    class_counts = clean_metadata_df[TARGET_COLUMN].value_counts().to_dict()
    add("target", "class_0_count", int(class_counts.get(0, 0)))
    add("target", "class_1_count", int(class_counts.get(1, 0)))
    add(
        "target",
        "class_1_rate",
        _safe_ratio(float(class_counts.get(1, 0)), len(clean_metadata_df)),
    )

    min_time = clean_metadata_df[TIME_START_COLUMN].min()
    max_time = clean_metadata_df[TIME_END_COLUMN].max()
    add("temporal", "run_start_min", str(min_time) if pd.notna(min_time) else "")
    add("temporal", "run_end_max", str(max_time) if pd.notna(max_time) else "")

    report_df = pd.DataFrame(rows)
    return report_df
