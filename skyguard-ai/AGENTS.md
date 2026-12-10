# SkyGuard AI — Agent Ground Rules (Spec Section 0)

1. **Causality is non-negotiable.** Score at time `t` uses only data with timestamps `<= t`. No centred windows, no future values, no fitting on validation or test periods.
2. **Never invent results.** Every number in reports, figures, and the dashboard must come from executed code.
3. **No point adjustment in evaluation.** Score events, not points. Compare all methods at the same false-alert budget.
4. **Do not silently delete data.** Flag first (`replay`, `out_of_order`, `missing`, `sentinel`, `imputed`), then derive a modelling copy.
5. **Keep three quantities separate everywhere:** anomaly score (`0..1`), fault confidence (`0..1`), severity (`Low`/`Medium`/`High`).
6. **Alerts are provisional and revisable.** Append revisions; never overwrite history.
7. **Configuration lives in YAML.** No magic numbers in code.
8. **CPU-friendly.** Everything runs on CPU in a reasonable time.
9. **Verify URLs and file headers before relying on them.** If Jena download fails, stop and ask for the file path rather than substituting another dataset.
10. **Verify every phase.** Run `pytest` and `ruff` before moving to the next phase; log design defaults and deviations in `docs/DECISIONS.md`.
