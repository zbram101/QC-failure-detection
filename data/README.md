# Data Folder

This project expects two CSV files in this folder:

1. `run_metadata.csv`
2. `sensor_timeseries.csv`

If these files do not exist, running the pipeline will generate synthetic data automatically.

## Expected schema

`run_metadata.csv` minimum columns:
- `run_id`
- `qc_fail` (0/1 target label)

Recommended metadata columns:
- `assay_type`
- `recipe_type`
- `instrument_id`
- `operator_id`
- `reagent_lot`
- `maintenance_days_since`
- `ambient_temp`
- `ambient_humidity`
- `setpoint_temperature`
- `setpoint_ph`

`sensor_timeseries.csv` minimum columns:
- `run_id`
- `time_idx`
- `temperature`
- `ph`
- `dissolved_oxygen`
- `pressure`
- `flow_rate`
- `agitation_speed`
- `vibration`
- `calibration_flag`
- `alarm_code`

