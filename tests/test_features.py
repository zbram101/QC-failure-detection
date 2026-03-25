import pandas as pd

from qc_failure_prediction.features import TARGET_COLUMN, build_model_table, summarize_run_features
from qc_failure_prediction.synthetic_data import generate_synthetic_bioprocess_data


def test_summarize_run_features_has_expected_columns() -> None:
    metadata_df, sensor_df = generate_synthetic_bioprocess_data(
        n_runs=12, run_length=30, random_state=7
    )
    features_df = summarize_run_features(sensor_df, early_fraction=1.0)

    assert "run_id" in features_df.columns
    assert "temperature_mean" in features_df.columns
    assert "temperature_slope" in features_df.columns
    assert "alarm_code_delta" in features_df.columns
    assert features_df["run_id"].nunique() == metadata_df["run_id"].nunique()


def test_build_model_table_keeps_target_and_row_count() -> None:
    metadata_df, sensor_df = generate_synthetic_bioprocess_data(
        n_runs=20, run_length=20, random_state=11
    )
    table_df = build_model_table(metadata_df, sensor_df, early_fraction=0.5)

    assert TARGET_COLUMN in table_df.columns
    assert table_df["run_id"].nunique() == metadata_df["run_id"].nunique()
    assert pd.api.types.is_integer_dtype(table_df[TARGET_COLUMN])

