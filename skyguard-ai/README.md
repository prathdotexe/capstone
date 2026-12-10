# SkyGuard AI — Python research pipeline

Causal anomaly detection and attribution for automatic weather-station telemetry.

This repository contains two distinct research tracks:
- **Jena Climate benchmark:** the existing full detector/evaluation stack described below.
- **DWD three-station pilot:** a reproducible ingestion, quality-audit, and per-station Isolation Forest baseline.

Do not pool their metrics or data without an explicitly designed cross-dataset experiment.

## DWD three-station pilot

The pilot covers DWD 10-minute air-temperature observations from 2020-01-01 through 2025-12-31:

| Station ID | Station |
|---|---|
| 00044 | Groessenkneten |
| 00073 | Aldersbach-Kramersepp |
| 00091 | Alsfeld-Eifa |

The archive ZIPs are intentionally not committed. The downloader uses retries, HTTP Range resume where supported, ZIP integrity checks, and a SHA-256 manifest.

From the repository root:

```bash
python skyguard-ai/scripts/download_dwd_pilot_archives.py
python skyguard-ai/scripts/parse_dwd_pilot_data.py
python skyguard-ai/scripts/train_dwd_baseline.py
python skyguard-ai/scripts/analyze_dwd_priority_events.py
streamlit run skyguard-ai/src/skyguard/app/dwd_dashboard.py
```

The `analyze_dwd_priority_events.py` command produces timestamp-level cross-station metrics, event summaries, and a Markdown report for the three previously reviewed two-hour windows. It compares exact timestamps only and does not interpolate missing station readings. The final command launches the local DWD dashboard.

Optional paths and model settings:

```bash
python skyguard-ai/scripts/parse_dwd_pilot_data.py --archive-dir /path/to/archives
python skyguard-ai/scripts/train_dwd_baseline.py --contamination 0.01 --test-fraction 0.30
```

Parser outputs:
- `data/processed/dwd/dwd_pilot_observations.parquet`
- `reports/data_quality/dwd_pilot_archive_manifest.csv`
- `reports/data_quality/dwd_pilot_data_quality.csv`
- `reports/data_quality/dwd_pilot_data_quality.txt`

Baseline outputs:
- `data/processed/dwd/dwd_pilot_anomaly_results.parquet`
- `models/dwd_baseline/isolation_forest_<station_id>.joblib`
- `reports/modeling/dwd/baseline_model_summary.csv/.txt`

The previous local pilot audit recorded 946,944 observations (315,648 per station), no duplicate station/timestamp pairs, no invalid timestamps or end markers, and pressure missing in 100% of the selected archive rows. Temperature and humidity were over 99.3% present. The parser regenerates these statistics from the actual ZIPs; do not treat the historical numbers as a substitute for a fresh run.

**Interpretation constraints:** DWD QN is a source quality flag, not a fault label. Missing readings are not automatically faults. Pressure is excluded from the baseline because it was entirely missing in the selected archives. Isolation Forest output is an unsupervised anomaly candidate, not a verified fault or calibrated fault probability. No labelled-fault precision/recall/accuracy is reported.

Configuration: [configs/dwd_pilot.yaml](configs/dwd_pilot.yaml) and [configs/dwd_priority_events.yaml](configs/dwd_priority_events.yaml).

## Jena Climate benchmark — reproduce end-to-end

1. Create the environment and install dependencies:

   ```bash
   python3 -m venv skyguard-ai/.venv
   ./skyguard-ai/.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r skyguard-ai/requirements.txt
   ./skyguard-ai/.venv/bin/pip install --no-deps -e skyguard-ai
   ```

2. Run the Jena pipeline in order:

   ```bash
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/fetch_jena.py
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/build_dataset.py
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/inject_faults.py
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/train_all.py
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/score_lstm.py
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/run_eval.py --stage calibrate
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/run_eval.py --stage ablations
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/run_eval.py --stage final
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/make_report.py
   ```

3. Launch the replay dashboard:

   ```bash
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/streamlit run skyguard-ai/src/skyguard/app/main.py
   ```

4. Run verification:

   ```bash
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/pytest skyguard-ai/tests -v
   ./skyguard-ai/.venv/bin/ruff check skyguard-ai/src skyguard-ai/scripts skyguard-ai/tests
   ```

## Current committed Jena benchmark snapshot

Source of truth: `reports/results.json` and generated `reports/results.md`.

- Dataset: Jena Climate 2009–2016 at 10-minute cadence.
- Test period: 2016; 8,784.2 station-hours.
- Headline budget: 0.5 incidents per 1,000 station-hours, calibrated on validation.
- Rules-only event recall: **90.7% (68/75)**.
- Full-system event recall: **76.0% (57/75)**.
- Full-system confirmed clean-incident rate: **0.46 per 1,000 station-hours**.
- Fault-confidence Brier score: **0.0376**.

The older 92.0% README headline was stale. The full-system result is 76.0%, while rules-only reaches 90.7% at the stated budget.

## Architecture and evaluation safeguards

- Strict causal scoring: a score at time `t` may use observations at or before `t` only.
- Chronological splits; preprocessing and scalers are fitted on training data only.
- Keep anomaly score (0–1), fault confidence (0–1), and severity separate.
- Preserve missing, sentinel, replay, out-of-order, and imputed data flags.
- Evaluate events without point adjustment and compare methods at a common false-alert budget.
- Alerts are provisional and revisable; preserve revision history.
- CPU-friendly execution is a design requirement.

See [AGENTS.md](AGENTS.md) and [docs/DECISIONS.md](docs/DECISIONS.md).
