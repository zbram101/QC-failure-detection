from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .modeling import run_capstone_pipeline
from .synthetic_data import save_synthetic_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the capstone QC-failure ML pipeline. Generates synthetic data if needed "
            "or when --force-generate is passed."
        )
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing input CSV files.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where reports, artifacts, and figures are written.",
    )
    parser.add_argument("--n-runs", type=int, default=600, help="Synthetic run count.")
    parser.add_argument("--run-length", type=int, default=120, help="Synthetic time steps per run.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--force-generate",
        action="store_true",
        help="Regenerate synthetic data even if CSVs already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    metadata_path = data_dir / "run_metadata.csv"
    sensor_path = data_dir / "sensor_timeseries.csv"

    if args.force_generate or (not metadata_path.exists()) or (not sensor_path.exists()):
        save_synthetic_data(
            data_dir=data_dir,
            n_runs=args.n_runs,
            run_length=args.run_length,
            random_state=args.seed,
        )

    metadata_df = pd.read_csv(metadata_path)
    sensor_df = pd.read_csv(sensor_path)

    results = run_capstone_pipeline(
        metadata_df=metadata_df,
        sensor_df=sensor_df,
        output_dir=output_dir,
        random_state=args.seed,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

