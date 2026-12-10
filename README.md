# SkyGuard AI

A research capstone for causal anomaly detection, fault attribution, and replay-based monitoring of automatic weather-station telemetry.

## Repository layout

- `skyguard-ai/`: Python research pipeline, detectors, evaluation, models, tests, and Streamlit dashboards.
- `src/`: React + Vite Jena evaluation portal.
- `skyguard-ai/reports/results.json`: machine-readable Jena benchmark results used by the portal.
- `skyguard-ai/reports/figures/`: generated Jena evaluation figures.

## Quick start

### Python research pipelines

Follow [skyguard-ai/README.md](skyguard-ai/README.md) for environment setup, Jena benchmark reproduction, DWD archive download and parsing, per-station baseline training, priority-event analysis, dashboards, and tests.

### React Jena evaluation portal

Requirements: Node.js compatible with the Vite version in `package.json`.

```bash
npm install
npm run lint
npm run build
npm run dev
```

The portal reads the committed Jena evaluation JSON and figures from `skyguard-ai/reports`. The Vite integration serves them at `/skyguard/results.json` and `/skyguard/fig*.png` during development and copies them into `dist/skyguard/` for production builds.

## Jena benchmark snapshot

These values are read from the committed `skyguard-ai/reports/results.json`; they are not claims about the separate DWD pilot.

- Dataset: Jena Climate 2009–2016, 10-minute cadence.
- Frozen test period: 2016.
- Test exposure: 8,784.2 station-hours.
- Headline validation-calibrated budget: 0.5 incidents per 1,000 station-hours.
- Rules-only event recall: **90.7% (68/75)**.
- Full-system event recall: **76.0% (57/75)**.
- Full-system test clean confirmed-incident rate: **0.46 per 1,000 station-hours**.
- Fault-confidence Brier score: **0.0376**.

The full system is not uniformly better than rules-only on this benchmark. Review the ablation and fault-type results rather than selecting a headline metric in isolation.

## DWD three-station pilot

The repository now includes a separate reproducible DWD workflow for stations 00044 (Groessenkneten), 00073 (Aldersbach-Kramersepp), and 00091 (Alsfeld-Eifa), covering 2020–2025.

- Resumable archive downloader with ZIP integrity checks and SHA-256 manifest.
- Parser retaining source quality flags, missingness flags, station identity, and archive provenance.
- Per-station chronological Isolation Forest baseline with training-only imputation/scaling and causal trailing features.
- Exact-timestamp cross-station analysis for three previously reviewed priority windows.
- Dedicated Streamlit dashboard for station trends, candidate anomalies, data quality, and event summaries.

The large DWD source ZIPs and generated Parquet/model artifacts are intentionally not committed. Run the DWD workflow locally using the instructions in [skyguard-ai/README.md](skyguard-ai/README.md). The previous local audit recorded 946,944 observations and pressure missing in 100% of selected archive rows; regenerate reports from the archives before using those figures in a final submission.

DWD and Jena are separate datasets. Do not concatenate them, share fitted models/thresholds, or compare their metrics as if they came from one benchmark. DWD anomaly candidates and cross-station agreement are not independently verified sensor faults.

## Scientific and engineering safeguards

See [skyguard-ai/AGENTS.md](skyguard-ai/AGENTS.md) and [skyguard-ai/docs/DECISIONS.md](skyguard-ai/docs/DECISIONS.md).

- Causal scoring: no future observations may influence a score at time *t*.
- Chronological splits; fit imputation and scaling on training data only.
- Anomaly score, fault confidence, and severity are distinct quantities.
- Missing, sentinel, replay, out-of-order, and imputed observations remain auditable.
- Event evaluation uses no point adjustment and compares methods at a common false-alert budget.
- Incident revisions are append-only; alerts remain provisional/revisable.
- Reported metrics must be generated from executed code.

## Security

Never commit `.env`, API keys, credentials, raw private data, or large generated binaries.
