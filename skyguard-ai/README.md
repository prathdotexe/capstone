# SkyGuard AI — Python research pipeline

Causal anomaly detection and attribution for automatic weather-station telemetry (temperature, pressure, humidity), benchmarked on the Jena Climate 2009–2016 archive.

## Reproduce end-to-end

1. Create the environment and install dependencies:

   ```bash
   python3 -m venv skyguard-ai/.venv
   ./skyguard-ai/.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r skyguard-ai/requirements.txt
   ./skyguard-ai/.venv/bin/pip install --no-deps -e skyguard-ai
   ```

2. Run the pipeline in order:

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

## Current committed benchmark snapshot

Source of truth: `reports/results.json` and the generated `reports/results.md`.

- Dataset: Jena Climate 2009–2016 at 10-minute cadence.
- Test period: 2016; 8,784.2 station-hours.
- Headline budget: 0.5 incidents per 1,000 station-hours, calibrated on validation.
- Rules-only event recall: **90.7% (68/75)**.
- Full-system event recall: **76.0% (57/75)**.
- Full-system confirmed clean-incident rate: **0.46 per 1,000 station-hours**.
- Fault-confidence Brier score: **0.0376**.

Do not use the older 92.0% README headline as the full-system result. The committed evaluation JSON and generated Markdown report agree on 76.0% full-system event recall. The rules-only system reaches 90.7% on this benchmark, so the added components require careful interpretation through the ablation report.

## Architecture and evaluation safeguards

- Strict causal scoring: a score at time `t` may use observations at or before `t` only.
- Chronological train/validation/test splits with purge gaps.
- Fit scalers and model parameters on training data only; calibrate thresholds on validation.
- Keep anomaly score (0–1), fault confidence (0–1), and severity (Low/Medium/High) separate.
- Keep raw data-quality flags and sidecars; do not silently discard replay, missing, sentinel, out-of-order, or imputed observations.
- Evaluate event-level recall with zero point adjustment and a common false-alert budget.
- Incident alerts are provisional and revisable; preserve revision history.
- CPU-friendly execution is a design requirement.

See [AGENTS.md](AGENTS.md) for mandatory agent rules and [docs/DECISIONS.md](docs/DECISIONS.md) for recorded design choices.

## Scope distinction: DWD pilot

This committed pipeline and its model artifacts are for the Jena Climate benchmark. The separate DWD three-station pilot analyses (including the 946,944-row checkpoint and priority-event analysis) are not interchangeable with these Jena results. Keep their provenance separate until the DWD source data, scripts, configuration, and reproducible evaluation are included in this repository.
