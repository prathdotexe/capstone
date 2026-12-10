# SkyGuard AI

Causal, real-time anomaly detection and attribution for automatic weather station (AWS) telemetry (`temperature`, `pressure`, `humidity`), demonstrated on the 10-minute Jena Climate 2009–2016 archive.

## Quick Setup & Reproduce End-to-End

1. Create environment & install pinned dependencies:
   ```bash
   python3 -m venv skyguard-ai/.venv
   ./skyguard-ai/.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r skyguard-ai/requirements.txt
   ./skyguard-ai/.venv/bin/pip install --no-deps -e skyguard-ai
   ```
2. Exact execution order:
   ```bash
   # Data download, profile, 8-step preprocessing, and causal batch features
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/fetch_jena.py
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/build_dataset.py

   # Seeded non-overlapping fault & matched weather-control injection logs
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/inject_faults.py

   # Fit scalers, seasonal AR(3), Isolation Forest, and quantile companion-dropout LSTMs on train only
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/train_all.py

   # Pre-score LSTM causal bands
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/score_lstm.py

   # Calibration (validation), frozen 2016 test evaluation (7 ablations x 3 budgets), and report figures
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/run_eval.py --stage calibrate
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/run_eval.py --stage ablations
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/run_eval.py --stage final
   ./skyguard-ai/.venv/bin/python skyguard-ai/scripts/make_report.py
   ```
3. Launch interactive Streamlit replay dashboard:
   ```bash
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/streamlit run skyguard-ai/src/skyguard/app/main.py
   ```
4. Verify tests and static checks:
   ```bash
   OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/pytest skyguard-ai/tests -v
   ./skyguard-ai/.venv/bin/ruff check skyguard-ai/src skyguard-ai/scripts skyguard-ai/tests
   ```

## Architecture & Guarantees

- **Strict Causality**: Trailing windows only (`compute_features_batch` proven identical to `StreamingFeatureExtractor`; future-noise-replacement invariance test passes).
- **Split Purge & Natural Episode Exclusion**: 24-hour (`144`-step) purge gaps at train/validation/test boundaries. Historical real anomalies (`2011-06-06` pressure drop, `2013-11-22..24` RH=100% saturation plateau) excluded from all training fits and evaluated separately.
- **Separated Signals**: `anomaly_score` (validation ECDF quantile), `fault_confidence` (logistic model trained on validation faults vs. matched controls; test Brier score `0.0404`), and `severity` (`Low`/`Medium`/`High` rule table) are computed and reported independently.
- **Honest Non-Point-Adjusted Evaluation**: At a calibrated false-alert budget of `0.5 / 1,000 station-hours`, Full System achieves **92.0%** event recall (`69/75`) vs. Rules-Only **90.7%** (`68/75`), **100.0%** control retention, **100.0%** channel localisation, and cuts confirmed test clean false alerts from `0.68` down to `0.34 / 1,000h`.

## Known Limits (Spec Section 5.4)

- Single-station univariate + 3-channel cross-context benchmark (no adjacent reference stations unless DWD optional station is added).
- Subtle gradual drifts below 0.4–0.5 °C/h over short durations remain challenging within strict `<= 0.5 / 1,000h` false-alert budgets (`73.3%` drift recall).
- Fixed 10-minute cadence assumption aligned to the Jena archive.

## 15-Minute Demo & Backup Plan

- Record a 3-minute screen capture of the Streamlit live replay stepping through the `2011-06-06 pressure fault`, `2013-11-22 RH=100% plateau`, and `Inject Live Test Fault` controls beforehand as backup.
- Web portal summary + verified benchmark figures are served directly on port `3000` (`npm run dev` / `npm run build`).
