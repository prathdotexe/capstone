# SkyGuard AI — Architecture & Design Decisions Log

## Step 0 Defaults & Prompt-vs-Spec Resolutions

1. **Repository root inside workspace (`skyguard-ai/`)**:
   - The workspace contains pre-existing Node/Vite applet files at `/app/applet`. All SkyGuard AI Python code, configs, data, models, reports, and tests live inside `/app/applet/skyguard-ai/` matching Spec Section 15 exactly.

2. **Python virtual environment & dependency bootstrapping**:
   - System `python3` (`3.11.2`) lacked `pip` and `ensurepip`. Created `skyguard-ai/.venv` with `--without-pip`, bootstrapped `pip 26.3` via `get-pip.py`, and installed CPU-only PyTorch (`torch==2.15.0+cpu`) plus the spec dependencies.
   - Added `matplotlib==3.11.2` (justified addition beyond Section 14's optional list) alongside `plotly==7.2.0` so `scripts/make_report.py` reliably renders static PNG figures on headless Linux without needing headless Chrome/Kaleido, while Plotly generates interactive HTML/dashboard charts.
   - Added `ruff==0.17.6` and `nbformat==5.11.1` for linting (Spec Section 0.10) and generating/executing `notebooks/01_profile.ipynb`.

3. **Prompt vs. Spec on Clean Training Subset (`fault_free_fit_year: 2012` vs. `2009–2013`)**:
   - Fit robust scales (`1.4826 * MAD`), feature scalers, and per-channel LSTMs on `fault_free_fit_year: 2012` (confirmed fault-free).
   - Fit the seasonal median table and Isolation Forest on `train` (`2009–2013`) strictly excluding `exclude_windows` with a purge margin (`purge_gap_steps = 144` steps = 24 hours around each window and at split boundaries).
   - Natural episodes (`2011-06-06` pressure fault and `2013-11-22` 100% RH plateau) are excluded from every fit and evaluated in a separate natural-episodes report.

4. **Incident Refractory Period & Continuous Rule Budget Calibration**:
   - Added `refractory_reports: 6` (60 minutes) to `configs/default.yaml` to merge consecutive threshold exceedances into one incident per Spec/Prompt Req #5.
   - Because hard binary rules cannot smoothly sweep a false-alert budget, Detector 1 outputs a continuous normalized exceedance ratio alongside discrete rule names, enabling `calibrate_threshold` to align Rules-only and every ML ablation to the exact same false-alert rate on fault-free validation data.

5. **LSTM Uncertainty & Companion Masking**:
   - Per-channel causal LSTMs predict 3 quantiles (`0.05`, `0.50`, `0.95`) trained with pinball loss (`L1` quantile loss) and random companion-channel dropout (`p = 0.5` during training, zeroed companion values + companion availability mask indicators) so one model per channel supports both full-context scoring and companion-withheld localisation.
   - Adjusted starting `lstm` hyperparameters on 2-vCPU hardware (within Spec Section 9's 36–72 input window and Section 17's "starting points" rule): `window=36`, `train_stride=3`, `batch=512`, `lr=0.002`, `epochs=15`, `patience=3`. Scoring evaluates every 10-minute step.

6. **Jena Climate Data Source**:
   - Verified `https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip` returns `HTTP/2 200` and contains `jena_climate_2009_2016.csv` (420,551 rows, verified 2 decimal places = 0.01 resolution).
