"""Detector 2 (part 1): Seasonal median + AR residual detector with baseline freeze."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skyguard.types import CHANNELS, Channel, Detector, DetectorOutput, History, Reading


class SeasonalResidualDetector(Detector):
    """Expected value by hour-of-day and day-of-year + causal AR correction + baseline freeze."""

    def __init__(
        self,
        seasonal_table: dict[Channel, np.ndarray],
        ar_coeffs: dict[Channel, np.ndarray],
        base_scales: dict[Channel, float],
        resolutions: dict[Channel, float],
        ar_lags: int,
        offset_alpha: float,
        scale_alpha: float,
        band_z: float,
        cadence_minutes: float,
        max_interp_steps: int,
    ) -> None:
        self.seasonal_table = seasonal_table
        self.ar_coeffs = ar_coeffs
        self.base_scales = base_scales
        self.resolutions = resolutions
        self.ar_lags = ar_lags
        self.offset_alpha = offset_alpha
        self.scale_alpha = scale_alpha
        self.band_z = band_z
        self.cadence_minutes = cadence_minutes
        self.max_interp_steps = max_interp_steps

        self.frozen: dict[Channel, bool] = {ch: False for ch in CHANNELS}
        self.freeze_enabled: bool = True
        self.online_offset: dict[Channel, float] = {ch: 0.0 for ch in CHANNELS}
        self.online_scale: dict[Channel, float] = {ch: float(base_scales[ch]) for ch in CHANNELS}
        self._resid_hist: dict[Channel, deque[float]] = {
            ch: deque([0.0] * ar_lags, maxlen=ar_lags) for ch in CHANNELS
        }
        self._prev_ts: datetime | None = None

    def reset_state(self) -> None:
        self.frozen = {ch: False for ch in CHANNELS}
        self.online_offset = {ch: 0.0 for ch in CHANNELS}
        self.online_scale = {ch: float(self.base_scales[ch]) for ch in CHANNELS}
        self._resid_hist = {
            ch: deque([0.0] * self.ar_lags, maxlen=self.ar_lags) for ch in CHANNELS
        }
        self._prev_ts = None

    def set_frozen(self, channel: Channel, is_frozen: bool) -> None:
        if self.freeze_enabled:
            self.frozen[channel] = is_frozen

    @classmethod
    def fit(
        cls,
        df_clean: pd.DataFrame,
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
    ) -> "SeasonalResidualDetector":
        train_df = df_clean[
            (df_clean["split"] == "train") & (~df_clean["exclude_from_fit"])
        ].copy()
        fit_year = int(default_cfg["splits"]["fault_free_fit_year"])
        fit_year_df = train_df[train_df["ts"].dt.year == fit_year].copy()

        day_win = int(default_cfg["seasonal"]["day_window_days"])
        ar_lags = int(default_cfg["seasonal"]["ar_lags"])
        offset_alpha = float(default_cfg["seasonal"]["offset_alpha"])
        scale_alpha = float(default_cfg["seasonal"]["scale_alpha"])
        band_z = float(default_cfg["seasonal"]["band_z"])
        cadence = float(default_cfg["dataset"]["cadence_minutes"])
        max_interp = int(default_cfg["features"]["max_interpolated_gap_steps"])

        doy_arr = train_df["ts"].dt.day_of_year.to_numpy(dtype=np.int32) - 1
        hour_arr = train_df["ts"].dt.hour.to_numpy(dtype=np.int32)

        seasonal_table: dict[Channel, np.ndarray] = {}
        ar_coeffs: dict[Channel, np.ndarray] = {}
        base_scales: dict[Channel, float] = {}
        resolutions: dict[Channel, float] = {}

        for ch in CHANNELS:
            res = float(channels_cfg["channels"][ch]["resolution"])
            resolutions[ch] = res
            vals = train_df[ch].to_numpy(dtype=np.float64)
            table = np.zeros((366, 24), dtype=np.float64)

            for h in range(24):
                h_mask = (hour_arr == h) & (~np.isnan(vals))
                h_doy = doy_arr[h_mask]
                h_vals = vals[h_mask]
                for d in range(366):
                    dist = np.abs(h_doy - d)
                    dist = np.minimum(dist, 366 - dist)
                    win_vals = h_vals[dist <= day_win]
                    table[d, h] = (
                        float(np.median(win_vals)) if len(win_vals) > 0 else float(np.nanmedian(vals))
                    )
            seasonal_table[ch] = table

            fy_doy = fit_year_df["ts"].dt.day_of_year.to_numpy(dtype=np.int32) - 1
            fy_hour = fit_year_df["ts"].dt.hour.to_numpy(dtype=np.int32)
            fy_vals = fit_year_df[ch].to_numpy(dtype=np.float64)
            fy_resid = fy_vals - table[fy_doy, fy_hour]

            valid = ~np.isnan(fy_resid)
            X_rows, y_rows = [], []
            for idx in range(ar_lags, len(fy_resid)):
                if valid[idx - ar_lags : idx + 1].all():
                    X_rows.append(fy_resid[idx - ar_lags : idx][::-1])
                    y_rows.append(fy_resid[idx])
            X = np.asarray(X_rows, dtype=np.float64)
            y = np.asarray(y_rows, dtype=np.float64)
            phi = np.linalg.solve(X.T @ X + 1e-4 * np.eye(ar_lags), X.T @ y)
            ar_coeffs[ch] = phi

            ar_err = y - X @ phi
            med_err = float(np.median(ar_err))
            mad_err = float(np.median(np.abs(ar_err - med_err)))
            base_scales[ch] = max(1.4826 * mad_err, res)

        return cls(
            seasonal_table=seasonal_table,
            ar_coeffs=ar_coeffs,
            base_scales=base_scales,
            resolutions=resolutions,
            ar_lags=ar_lags,
            offset_alpha=offset_alpha,
            scale_alpha=scale_alpha,
            band_z=band_z,
            cadence_minutes=cadence,
            max_interp_steps=max_interp,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seasonal_table": {ch: self.seasonal_table[ch].tolist() for ch in CHANNELS},
            "ar_coeffs": {ch: self.ar_coeffs[ch].tolist() for ch in CHANNELS},
            "base_scales": self.base_scales,
            "resolutions": self.resolutions,
            "ar_lags": self.ar_lags,
            "offset_alpha": self.offset_alpha,
            "scale_alpha": self.scale_alpha,
            "band_z": self.band_z,
            "cadence_minutes": self.cadence_minutes,
            "max_interp_steps": self.max_interp_steps,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "SeasonalResidualDetector":
        with path.open("r", encoding="utf-8") as f:
            p = json.load(f)
        return cls(
            seasonal_table={
                ch: np.asarray(p["seasonal_table"][ch], dtype=np.float64) for ch in CHANNELS
            },
            ar_coeffs={ch: np.asarray(p["ar_coeffs"][ch], dtype=np.float64) for ch in CHANNELS},
            base_scales={ch: float(p["base_scales"][ch]) for ch in CHANNELS},
            resolutions={ch: float(p["resolutions"][ch]) for ch in CHANNELS},
            ar_lags=int(p["ar_lags"]),
            offset_alpha=float(p["offset_alpha"]),
            scale_alpha=float(p["scale_alpha"]),
            band_z=float(p["band_z"]),
            cadence_minutes=float(p["cadence_minutes"]),
            max_interp_steps=int(p["max_interp_steps"]),
        )

    def _climatology_at(self, t: datetime, ch: Channel) -> float:
        doy_idx = min(max(t.timetuple().tm_yday - 1, 0), 365)
        return float(self.seasonal_table[ch][doy_idx, t.hour])

    def update(self, reading: Reading, history: History) -> list[DetectorOutput]:
        if self._prev_ts is not None:
            gap_min = (reading.t - self._prev_ts).total_seconds() / 60.0
            if gap_min > self.cadence_minutes * (self.max_interp_steps + 1) + 1e-6:
                for ch in CHANNELS:
                    self._resid_hist[ch] = deque([0.0] * self.ar_lags, maxlen=self.ar_lags)
                    self.online_offset[ch] = 0.0

        self._prev_ts = reading.t
        outputs: list[DetectorOutput] = []

        for ch in CHANNELS:
            val = reading.values.get(ch)
            clim = self._climatology_at(reading.t, ch)
            scale = max(self.online_scale[ch], self.resolutions[ch])

            if val is None or np.isnan(val) or "missing" in reading.flags:
                outputs.append(
                    DetectorOutput(
                        channel=ch,
                        score=0.0,
                        reason_code="SEASONAL_MISSING",
                        forecast_low=clim - self.band_z * scale,
                        forecast_high=clim + self.band_z * scale,
                        forecast_mid=clim,
                    )
                )
                continue

            val = float(val)
            hist_arr = np.fromiter(self._resid_hist[ch], dtype=np.float64)[::-1]
            ar_pred = float(np.dot(self.ar_coeffs[ch], hist_arr))
            forecast_mid = clim + self.online_offset[ch] + ar_pred
            err = val - forecast_mid
            z_score = abs(err) / scale

            f_low = forecast_mid - self.band_z * scale
            f_high = forecast_mid + self.band_z * scale

            if not self.frozen[ch]:
                raw_resid = val - (clim + self.online_offset[ch])
                self._resid_hist[ch].append(raw_resid)
                self.online_offset[ch] = (
                    (1.0 - self.offset_alpha) * self.online_offset[ch]
                    + self.offset_alpha * (val - clim)
                )
                capped_abs_err = min(abs(err), 4.0 * scale)
                updated_scale = (
                    (1.0 - self.scale_alpha) * self.online_scale[ch]
                    + self.scale_alpha * (1.4826 * capped_abs_err)
                )
                self.online_scale[ch] = max(
                    updated_scale, self.resolutions[ch], 0.5 * self.base_scales[ch]
                )

            outputs.append(
                DetectorOutput(
                    channel=ch,
                    score=float(z_score),
                    reason_code="SEASONAL_RESIDUAL",
                    forecast_low=float(f_low),
                    forecast_high=float(f_high),
                    forecast_mid=float(forecast_mid),
                    metadata={
                        "climatology": float(clim),
                        "ar_pred": float(ar_pred),
                        "online_offset": float(self.online_offset[ch]),
                        "scale": float(scale),
                        "frozen": bool(self.frozen[ch]),
                    },
                )
            )

        return outputs
