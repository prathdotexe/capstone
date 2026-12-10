# SkyGuard AI

A research capstone for causal anomaly detection, fault attribution, and replay-based monitoring of automatic weather-station telemetry.

## Repository layout

- `skyguard-ai/`: Python research pipeline, detectors, evaluation, models, tests, and Streamlit replay dashboard.
- `src/`: React + Vite evaluation portal.
- `skyguard-ai/reports/results.json`: machine-readable benchmark results used by the portal.
- `skyguard-ai/reports/figures/`: generated evaluation figures.

## Quick start

### Python research pipeline

Follow [skyguard-ai/README.md](skyguard-ai/README.md) for environment setup, data preparation, model training, evaluation, report generation, replay dashboard launch, and tests.

### React evaluation portal

Requirements: Node.js compatible with the Vite version in `package.json`.

```bash
npm install
npm run lint
npm run build
npm run dev
```

The portal reads the committed evaluation JSON and figures from `skyguard-ai/reports`. The Vite integration serves them at `/skyguard/results.json` and `/skyguard/fig*.png` during development and copies them into `dist/skyguard/` for production builds.

## Current benchmark snapshot

These values are read from the committed `skyguard-ai/reports/results.json`; they are not claims about the separate DWD pilot workflow.

- Dataset: Jena Climate 2009–2016, 10-minute cadence.
- Frozen test period: 2016.
- Test exposure: 8,784.2 station-hours.
- Evaluation: event-level recall without point adjustment.
- Headline validation-calibrated budget: 0.5 incidents per 1,000 station-hours.
- Rules-only event recall: **90.7% (68/75)**.
- Full-system event recall: **76.0% (57/75)**.
- Full-system test clean confirmed-incident rate: **0.46 per 1,000 station-hours**.
- Fault-confidence Brier score: **0.0376**.

The full system is not uniformly better than rules-only on this benchmark. The ablation and fault-type results in the generated report should be reviewed rather than selecting a headline metric in isolation.

## Scientific and engineering safeguards

See [skyguard-ai/AGENTS.md](skyguard-ai/AGENTS.md) and [skyguard-ai/docs/DECISIONS.md](skyguard-ai/docs/DECISIONS.md).

- Causal scoring: no future observations may influence a score at time *t*.
- Train/validation/test chronology and purge gaps must be preserved.
- Anomaly score, fault confidence, and severity are distinct quantities.
- Incident revisions are append-only and alerts remain provisional/revisable.
- Evaluation is event-level and uses no point adjustment.
- Missing, sentinel, replay, out-of-order, and imputed observations must remain auditable.
- Reported metrics must be generated from executed evaluation code.

## Dataset scope and provenance

The committed benchmark artifacts and model files describe the Jena Climate experiment. They must not be presented as results from the separate three-station DWD pilot. The DWD pilot's data-quality findings and priority-event analyses are a distinct research track and need their own reproducible data inputs, configuration, scripts, and reports before they can be integrated or compared.

## Security

Never commit `.env`, API keys, credentials, or private data. Use `.env.example` only as a template.
