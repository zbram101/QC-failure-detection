from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_bioprocess_data(
    n_runs: int = 600,
    run_length: int = 120,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic metadata and sensor time-series for QC failure modeling."""
    rng = np.random.default_rng(random_state)

    assay_types = np.array(["mAb", "vaccine", "enzyme"])
    recipe_types = np.array(["RCP_A", "RCP_B", "RCP_C"])
    instruments = np.array([f"INST_{i}" for i in range(1, 9)])
    operators = np.array([f"OP_{i:02d}" for i in range(1, 13)])
    reagent_lots = np.array([f"LOT_{i:03d}" for i in range(1, 35)])

    instrument_bias = {inst: rng.normal(0.0, 0.35) for inst in instruments}
    operator_bias = {op: rng.normal(0.0, 0.20) for op in operators}
    lot_risk = {lot: rng.normal(0.0, 0.25) for lot in reagent_lots}

    metadata_rows: list[dict[str, object]] = []
    sensor_rows: list[dict[str, object]] = []

    start_anchor = pd.Timestamp("2024-01-01 06:00:00")
    denominator = max(run_length - 1, 1)

    for idx in range(n_runs):
        run_id = f"RUN_{idx + 1:05d}"
        assay_type = str(rng.choice(assay_types))
        recipe_type = str(rng.choice(recipe_types))
        instrument_id = str(rng.choice(instruments))
        operator_id = str(rng.choice(operators))
        reagent_lot = str(rng.choice(reagent_lots))

        maintenance_days_since = int(rng.integers(1, 45))
        ambient_temp = float(rng.normal(22.0, 2.1))
        ambient_humidity = float(np.clip(rng.normal(47.0, 10.0), 25.0, 80.0))
        setpoint_temperature = float(np.clip(rng.normal(37.0, 0.8), 35.0, 39.0))
        setpoint_ph = float(np.clip(rng.normal(7.05, 0.08), 6.8, 7.3))

        assay_risk = {"mAb": -0.1, "vaccine": 0.2, "enzyme": 0.0}[assay_type]
        recipe_risk = {"RCP_A": -0.15, "RCP_B": 0.1, "RCP_C": 0.0}[recipe_type]

        risk_logit = (
            -1.8
            + instrument_bias[instrument_id]
            + operator_bias[operator_id]
            + lot_risk[reagent_lot]
            + assay_risk
            + recipe_risk
            + 0.035 * (maintenance_days_since - 20)
            + 0.08 * (ambient_temp - 22)
            + rng.normal(0.0, 0.25)
        )

        qc_fail = int(rng.random() < _sigmoid(risk_logit))

        start_time = start_anchor + pd.Timedelta(hours=int(idx * 8 + rng.integers(0, 3)))
        end_time = start_time + pd.Timedelta(minutes=int(run_length * 5))

        metadata_rows.append(
            {
                "run_id": run_id,
                "batch_id": f"BATCH_{idx + 1:05d}",
                "assay_type": assay_type,
                "recipe_type": recipe_type,
                "instrument_id": instrument_id,
                "operator_id": operator_id,
                "reagent_lot": reagent_lot,
                "maintenance_days_since": maintenance_days_since,
                "ambient_temp": round(ambient_temp, 3),
                "ambient_humidity": round(ambient_humidity, 3),
                "setpoint_temperature": round(setpoint_temperature, 3),
                "setpoint_ph": round(setpoint_ph, 4),
                "run_start_time": start_time.isoformat(),
                "run_end_time": end_time.isoformat(),
                "qc_fail": qc_fail,
            }
        )

        run_noise_scale = 1.0 + 0.3 * qc_fail + rng.uniform(-0.05, 0.1)

        for t in range(run_length):
            progress = t / denominator
            cyc = np.sin(2 * np.pi * progress)

            temperature = (
                setpoint_temperature
                + 0.30 * cyc
                + 0.08 * np.cos(4 * np.pi * progress)
                + rng.normal(0.0, 0.12 * run_noise_scale)
            )
            ph = (
                setpoint_ph
                + 0.03 * np.cos(2 * np.pi * progress)
                + rng.normal(0.0, 0.015 * run_noise_scale)
            )
            dissolved_oxygen = (
                46.0
                + 3.2 * np.sin(np.pi * progress)
                + rng.normal(0.0, 0.45 * run_noise_scale)
            )
            pressure = 1.9 + 0.08 * cyc + rng.normal(0.0, 0.03 * run_noise_scale)
            flow_rate = 12.5 + 0.5 * np.cos(2 * np.pi * progress) + rng.normal(0.0, 0.15)
            agitation_speed = 300 + 14 * np.sin(1.5 * np.pi * progress) + rng.normal(0.0, 2.4)
            vibration = 0.24 + 0.03 * abs(cyc) + abs(rng.normal(0.0, 0.015 * run_noise_scale))

            if qc_fail and progress > 0.60:
                drift = progress - 0.60
                temperature += 1.2 * drift + rng.normal(0.0, 0.05)
                ph -= 0.35 * drift + rng.normal(0.0, 0.01)
                dissolved_oxygen -= 6.5 * drift + rng.normal(0.0, 0.2)
                pressure += 0.45 * drift + rng.normal(0.0, 0.02)
                flow_rate -= 1.2 * drift + rng.normal(0.0, 0.08)
                agitation_speed += 28 * drift + rng.normal(0.0, 1.6)
                vibration += 0.36 * drift + abs(rng.normal(0.0, 0.015))

            alarm_rate = 0.01 + (0.12 if qc_fail and progress > 0.55 else 0.0)
            calibration_rate = 0.002 + (0.012 if qc_fail else 0.0)

            sensor_rows.append(
                {
                    "run_id": run_id,
                    "time_idx": t,
                    "temperature": round(float(temperature), 5),
                    "ph": round(float(ph), 5),
                    "dissolved_oxygen": round(float(dissolved_oxygen), 5),
                    "pressure": round(float(pressure), 5),
                    "flow_rate": round(float(flow_rate), 5),
                    "agitation_speed": round(float(agitation_speed), 5),
                    "vibration": round(float(vibration), 5),
                    "calibration_flag": int(rng.random() < calibration_rate),
                    "alarm_code": int(rng.random() < alarm_rate),
                }
            )

    metadata_df = pd.DataFrame(metadata_rows)
    sensor_df = pd.DataFrame(sensor_rows)
    return metadata_df, sensor_df


def save_synthetic_data(
    data_dir: Path,
    n_runs: int = 600,
    run_length: int = 120,
    random_state: int = 42,
) -> tuple[Path, Path]:
    """Generate and store synthetic training data to CSV files."""
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata_df, sensor_df = generate_synthetic_bioprocess_data(
        n_runs=n_runs,
        run_length=run_length,
        random_state=random_state,
    )
    metadata_path = data_dir / "run_metadata.csv"
    sensor_path = data_dir / "sensor_timeseries.csv"
    metadata_df.to_csv(metadata_path, index=False)
    sensor_df.to_csv(sensor_path, index=False)
    return metadata_path, sensor_path

