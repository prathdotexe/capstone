# SkyGuard AI — Architecture & Design Decisions Log

## Step 0 Defaults & Prompt-vs-Spec Resolutions

1. **Repository root inside workspace (`skyguard-ai/`)**:
   - The workspace contains pre-existing Node/Vite applet files. All SkyGuard AI Python code, configs, data, models, reports, and tests live inside `skyguard-ai/`.

2. **Python virtual environment & dependency bootstrapping**:
   - CPU-only PyTorch is used for the Jena research pipeline.
   - Matplotlib is used for static report figures; Plotly for interactive charts.
   - Ruff and pytest are part of the verification workflow.

3. **Jena chronological training design**:
   - Fit robust scales, scalers, and model parameters on training data only.
   - Preserve chronological splits and purge gaps.
   - Natural episodes are evaluated separately from injected fault scenarios.

4. **Incident and score semantics**:
   - Keep anomaly score, fault confidence, and severity distinct.
   - Alerts remain provisional and revisable; revisions are append-only.
   - Evaluate event-level recall with no point adjustment at a common false-alert budget.

5. **Jena Climate data source**:
   - Verified TensorFlow-hosted Jena Climate archive; 420,551 rows at 10-minute cadence.

## DWD Pilot — Added 2026-12-10

6. **Independent dataset track**:
   - DWD pilot data is a separate 2020–2025 three-station dataset. It must not be concatenated with Jena Climate or share its fitted scalers, models, thresholds, or benchmark metrics.

7. **Station identity and time**:
   - Preserve DWD station identifiers as five-character strings: 00044, 00073, and 00091.
   - Parse the DWD `MESS_DATUM` field as `YYYYMMDDHHMM`. Retain the source timestamp as supplied (naive UTC representation); timezone conversion must be explicitly documented if introduced.

8. **Missingness and source quality**:
   - Convert DWD `-999` sentinels to missing values and retain per-variable missingness flags.
   - Preserve source QN and EOR validity. QN is not a fault label.
   - The pilot archive audit showed pressure missing in 100% of rows. Exclude pressure from the baseline model rather than imputing an unavailable sensor.

9. **DWD baseline model**:
   - Fit one Isolation Forest per station to avoid mixing regional climate regimes.
   - Use a chronological 70/30 train/test split; fit imputation and scaling on the training segment only.
   - All temporal features are trailing/causal. Contamination is a model parameter, not an estimate of true fault prevalence.
   - With no independently labelled faults, report candidate counts and score distributions only; do not report supervised accuracy, precision, recall, or F1.

10. **Raw data distribution**:
    - Do not commit the large DWD archive ZIPs or generated Parquet/model binaries. Keep archive acquisition reproducible through manifests and SHA-256 checksums.

11. **DWD priority-window analysis**:
    - Preserve the three previously reviewed windows as explicit configuration, not hidden code constants.
    - Align station observations on exact timestamps only; never interpolate cross-station readings for corroboration.
    - Treat simultaneous model flags as descriptive agreement, not independent physical confirmation.
    - The priority-window output is a new run of the committed DWD baseline; previously reported local metrics are not assumed to reproduce exactly until the new pipeline is executed against the same archives.
12. **Resource limits**:
    - Fit DWD station models sequentially (`n_jobs=1`) to avoid high peak memory use on the 8 GB M1 development machine.
