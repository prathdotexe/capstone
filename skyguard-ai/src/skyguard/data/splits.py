"""Chronological split helpers and training-only robust scales."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skyguard.types import CHANNELS, Channel


def assign_splits(
    ts: pd.Series,
    default_cfg: dict[str, Any],
) -> tuple[pd.Series, pd.Series]:
    splits_cfg = default_cfg["splits"]
    cadence = int(default_cfg["dataset"]["cadence_minutes"])
    purge_td = pd.Timedelta(minutes=int(splits_cfg["purge_gap_steps"]) * cadence)
    margin_td = pd.Timedelta(minutes=int(splits_cfg["exclude_margin_steps"]) * cadence)

    tz = ts.dt.tz

    def _parse_bound(s: str, end_of_day: bool = False) -> pd.Timestamp:
        t = pd.Timestamp(s)
        if end_of_day and len(s) <= 10:
            t = t + pd.Timedelta(hours=23, minutes=59, seconds=59)
        if tz is not None and t.tzinfo is None:
            t = t.tz_localize(tz)
        return t

    tr_start = _parse_bound(splits_cfg["train"][0])
    tr_end = _parse_bound(splits_cfg["train"][1], end_of_day=True)
    va_start = _parse_bound(splits_cfg["validation"][0])
    va_end = _parse_bound(splits_cfg["validation"][1], end_of_day=True)
    te_start = _parse_bound(splits_cfg["test"][0])
    te_end = _parse_bound(splits_cfg["test"][1], end_of_day=True)

    split = pd.Series("unassigned", index=ts.index, dtype=object)
    split.loc[(ts >= tr_start) & (ts <= tr_end)] = "train"
    split.loc[(ts >= va_start) & (ts <= va_end)] = "validation"
    split.loc[(ts >= te_start) & (ts <= te_end)] = "test"

    exclude_from_fit = pd.Series(False, index=ts.index, dtype=bool)
    for w_start, w_end in splits_cfg.get("exclude_windows", []):
        ws = _parse_bound(w_start) - margin_td
        we = _parse_bound(w_end) + margin_td
        exclude_from_fit = exclude_from_fit | ((ts >= ws) & (ts <= we))

    for boundary in (va_start, te_start):
        exclude_from_fit = exclude_from_fit | (
            (ts >= boundary - purge_td) & (ts < boundary + purge_td)
        )

    return split, exclude_from_fit


def compute_robust_scales(
    df_clean: pd.DataFrame,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> dict[Channel, dict[str, float]]:
    fit_year = int(default_cfg["splits"]["fault_free_fit_year"])
    fit_df = df_clean[
        (df_clean["split"] == "train")
        & (df_clean["ts"].dt.year == fit_year)
        & (~df_clean["exclude_from_fit"])
    ]
    if len(fit_df) == 0:
        raise ValueError(f"No rows available for fault_free_fit_year={fit_year}")

    scales: dict[Channel, dict[str, float]] = {}
    for ch in CHANNELS:
        res = float(channels_cfg["channels"][ch]["resolution"])
        vals = fit_df[ch].dropna().to_numpy(dtype=float)
        med = float(np.median(vals))
        mad_val = float(np.median(np.abs(vals - med)))
        value_scale = max(1.4826 * mad_val, res)

        diffs = (
            fit_df[ch].diff().where(fit_df["segment_id"].diff() == 0).dropna().to_numpy(dtype=float)
        )
        med_diff = float(np.median(diffs))
        mad_step = float(np.median(np.abs(diffs - med_diff)))
        step_scale = max(1.4826 * mad_step, res)

        scales[ch] = {
            "median": med,
            "mad_value": mad_val,
            "value_scale": value_scale,
            "mad_step": mad_step,
            "step_scale": step_scale,
            "resolution": res,
        }
    return scales


def save_robust_scales(scales: dict[Channel, dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(scales, f, indent=2)
