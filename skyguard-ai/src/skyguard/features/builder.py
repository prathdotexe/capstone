"""Vectorized batch and streaming causal feature engineering (Spec Section 8)."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from skyguard.types import CHANNELS, Channel, Reading

_MAGNUS_A = 17.625
_MAGNUS_B = 243.04


def magnus_dew_point(temp_c: np.ndarray | float, rh_pct: np.ndarray | float) -> np.ndarray | float:
    rh_clipped = np.clip(rh_pct, 1e-3, 100.0)
    gamma = np.log(rh_clipped / 100.0) + (_MAGNUS_A * temp_c) / (_MAGNUS_B + temp_c)
    return (_MAGNUS_B * gamma) / (_MAGNUS_A - gamma)


def _ols_slope_1d(y: np.ndarray) -> float:
    k = len(y)
    if k < 2:
        return 0.0
    x_mean = 0.5 * (k - 1)
    denom = k * (k * k - 1.0) / 12.0
    idx = np.arange(k, dtype=np.float64)
    return float(np.dot(idx - x_mean, y) / denom)


def _segment_rolling_stats(
    vals: np.ndarray,
    windows: list[int],
    persistence_windows: list[int],
    slope_windows: list[int],
    resolution: float,
) -> dict[str, np.ndarray]:
    n = len(vals)
    out: dict[str, np.ndarray] = {}

    diff_1 = np.empty(n, dtype=np.float64)
    diff_1[0] = np.nan
    if n > 1:
        diff_1[1:] = np.diff(vals)
    abs_step = np.abs(diff_1)
    out["diff_1"] = diff_1
    out["abs_step"] = abs_step

    run_len = np.ones(n, dtype=np.float64)
    half_res = 0.5 * resolution
    for i in range(1, n):
        if abs(vals[i] - vals[i - 1]) < half_res:
            run_len[i] = run_len[i - 1] + 1.0
    out["run_length"] = run_len

    for w in windows:
        mean_arr = np.empty(n, dtype=np.float64)
        std_arr = np.empty(n, dtype=np.float64)
        rng_arr = np.empty(n, dtype=np.float64)
        warm = min(n, w - 1)
        for i in range(warm):
            sl = vals[: i + 1]
            mean_arr[i] = float(np.mean(sl))
            std_arr[i] = float(np.std(sl, ddof=0))
            rng_arr[i] = float(np.max(sl) - np.min(sl))
        if n >= w:
            view = sliding_window_view(vals, w)
            mean_arr[w - 1 :] = view.mean(axis=1)
            std_arr[w - 1 :] = view.std(axis=1, ddof=0)
            rng_arr[w - 1 :] = view.max(axis=1) - view.min(axis=1)
        out[f"mean_{w}"] = mean_arr
        out[f"std_{w}"] = std_arr
        out[f"range_{w}"] = rng_arr

    q_vals = np.round(vals / resolution).astype(np.int64)
    for w in persistence_windows:
        uniq_arr = np.empty(n, dtype=np.float64)
        warm = min(n, w - 1)
        for i in range(warm):
            uniq_arr[i] = float(len(np.unique(q_vals[: i + 1])))
        if n >= w:
            q_view = np.sort(sliding_window_view(q_vals, w), axis=1)
            uniq_arr[w - 1 :] = 1.0 + np.sum(np.diff(q_view, axis=1) != 0, axis=1)
        out[f"unique_{w}"] = uniq_arr

    w_vf = persistence_windows[0]
    std_vf = np.empty(n, dtype=np.float64)
    warm_vf = min(n, w_vf - 1)
    for i in range(warm_vf):
        std_vf[i] = float(np.std(vals[: i + 1], ddof=0))
    if n >= w_vf:
        std_vf[w_vf - 1 :] = sliding_window_view(vals, w_vf).std(axis=1, ddof=0)
    var_floor = np.zeros(n, dtype=np.float64)
    if n > 1:
        var_floor[1:] = (std_vf[1:] <= resolution).astype(np.float64)
    out["var_floor_flag"] = var_floor

    for w in slope_windows:
        slope_arr = np.zeros(n, dtype=np.float64)
        warm = min(n, w - 1)
        for i in range(1, warm):
            slope_arr[i] = _ols_slope_1d(vals[: i + 1])
        if n >= w:
            weights = (np.arange(w, dtype=np.float64) - 0.5 * (w - 1)) / (
                w * (w * w - 1.0) / 12.0
            )
            slope_arr[w - 1 :] = sliding_window_view(vals, w) @ weights
        out[f"slope_{w}"] = slope_arr

    return out


def get_feature_columns(default_cfg: dict[str, Any]) -> list[str]:
    windows = [int(w) for w in default_cfg["features"]["windows"]]
    pers_windows = [int(w) for w in default_cfg["features"]["persistence_windows"]]
    slope_windows = [int(w) for w in default_cfg["features"]["slope_windows"]]

    cols: list[str] = []
    for ch in CHANNELS:
        cols.extend(
            [ch, f"{ch}_diff_1", f"{ch}_abs_step", f"{ch}_run_length", f"{ch}_var_floor_flag"]
        )
        for w in windows:
            cols.extend([f"{ch}_mean_{w}", f"{ch}_std_{w}", f"{ch}_range_{w}"])
        for w in pers_windows:
            cols.append(f"{ch}_unique_{w}")
        for w in slope_windows:
            cols.append(f"{ch}_slope_{w}")
        cols.append(f"{ch}_rate_norm")

    cols.extend(
        [
            "pressure_tendency_3h",
            "hour_sin",
            "hour_cos",
            "doy_sin",
            "doy_cos",
            "temp_rh_step_sign_agree",
            "p_t_step_diff",
            "p_t_step_abs_ratio",
            "dew_point_spread",
            "minutes_since_prev",
            "flag_replay",
            "flag_imputed",
        ]
    )
    return cols


FEATURE_COLUMNS: list[str] = [
    "temperature", "temperature_diff_1", "temperature_abs_step",
    "temperature_run_length", "temperature_var_floor_flag",
    "temperature_mean_6", "temperature_std_6", "temperature_range_6",
    "temperature_mean_36", "temperature_std_36", "temperature_range_36",
    "temperature_mean_144", "temperature_std_144", "temperature_range_144",
    "temperature_unique_12", "temperature_unique_36",
    "temperature_slope_6", "temperature_slope_36", "temperature_rate_norm",
    "pressure", "pressure_diff_1", "pressure_abs_step",
    "pressure_run_length", "pressure_var_floor_flag",
    "pressure_mean_6", "pressure_std_6", "pressure_range_6",
    "pressure_mean_36", "pressure_std_36", "pressure_range_36",
    "pressure_mean_144", "pressure_std_144", "pressure_range_144",
    "pressure_unique_12", "pressure_unique_36",
    "pressure_slope_6", "pressure_slope_36", "pressure_rate_norm",
    "humidity", "humidity_diff_1", "humidity_abs_step",
    "humidity_run_length", "humidity_var_floor_flag",
    "humidity_mean_6", "humidity_std_6", "humidity_range_6",
    "humidity_mean_36", "humidity_std_36", "humidity_range_36",
    "humidity_mean_144", "humidity_std_144", "humidity_range_144",
    "humidity_unique_12", "humidity_unique_36",
    "humidity_slope_6", "humidity_slope_36", "humidity_rate_norm",
    "pressure_tendency_3h",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "temp_rh_step_sign_agree", "p_t_step_diff", "p_t_step_abs_ratio",
    "dew_point_spread",
    "minutes_since_prev", "flag_replay", "flag_imputed",
]


def _seasonal_time_encodings(ts_series: pd.Series) -> dict[str, np.ndarray]:
    hour_frac = ts_series.dt.hour + ts_series.dt.minute / 60.0
    doy = ts_series.dt.day_of_year.astype(np.float64)
    hour_ang = 2.0 * np.pi * hour_frac / 24.0
    doy_ang = 2.0 * np.pi * (doy - 1.0) / 365.25
    return {
        "hour_sin": np.sin(hour_ang).to_numpy(dtype=np.float64),
        "hour_cos": np.cos(hour_ang).to_numpy(dtype=np.float64),
        "doy_sin": np.sin(doy_ang).to_numpy(dtype=np.float64),
        "doy_cos": np.cos(doy_ang).to_numpy(dtype=np.float64),
    }


def compute_features_batch(
    df: pd.DataFrame,
    robust_scales: dict[Channel, dict[str, float]],
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> pd.DataFrame:
    windows = [int(w) for w in default_cfg["features"]["windows"]]
    pers_windows = [int(w) for w in default_cfg["features"]["persistence_windows"]]
    slope_windows = [int(w) for w in default_cfg["features"]["slope_windows"]]
    tend_steps = int(default_cfg["features"]["pressure_tendency_steps"])

    n_total = len(df)
    feat_cols = get_feature_columns(default_cfg)
    result_data: dict[str, np.ndarray] = {
        c: np.full(n_total, np.nan, dtype=np.float64) for c in feat_cols
    }

    for ch in CHANNELS:
        result_data[ch] = df[ch].to_numpy(dtype=np.float64)

    result_data.update(_seasonal_time_encodings(df["ts"]))
    result_data["minutes_since_prev"] = (
        df["minutes_since_prev"].to_numpy(dtype=np.float64)
        if "minutes_since_prev" in df.columns
        else np.full(n_total, float(default_cfg["dataset"]["cadence_minutes"]), dtype=np.float64)
    )
    result_data["flag_replay"] = (
        df["flag_replay"].astype(np.float64).to_numpy()
        if "flag_replay" in df.columns
        else np.zeros(n_total, dtype=np.float64)
    )
    result_data["flag_imputed"] = (
        df["flag_imputed"].astype(np.float64).to_numpy()
        if "flag_imputed" in df.columns
        else np.zeros(n_total, dtype=np.float64)
    )

    valid_mask = (~df[list(CHANNELS)].isna().any(axis=1)).to_numpy()
    seg_vals = (
        df["segment_id"].to_numpy() if "segment_id" in df.columns else np.zeros(n_total, dtype=np.int64)
    )

    i = 0
    while i < n_total:
        if not valid_mask[i]:
            i += 1
            continue
        seg_id = seg_vals[i]
        j = i + 1
        while j < n_total and valid_mask[j] and seg_vals[j] == seg_id:
            j += 1

        sl = slice(i, j)
        for ch in CHANNELS:
            res = float(channels_cfg["channels"][ch]["resolution"])
            vals = result_data[ch][sl]
            stats = _segment_rolling_stats(vals, windows, pers_windows, slope_windows, res)
            for k, arr in stats.items():
                result_data[f"{ch}_{k}"][sl] = arr
            step_scale = float(robust_scales[ch]["step_scale"])
            result_data[f"{ch}_rate_norm"][sl] = stats["diff_1"] / step_scale

        seg_len = j - i
        if seg_len > tend_steps:
            p_seg = result_data["pressure"][sl]
            tend = np.full(seg_len, np.nan, dtype=np.float64)
            tend[tend_steps:] = p_seg[tend_steps:] - p_seg[:-tend_steps]
            result_data["pressure_tendency_3h"][sl] = tend

        i = j

    dt = result_data["temperature_diff_1"]
    drh = result_data["humidity_diff_1"]
    result_data["temp_rh_step_sign_agree"] = np.where(
        np.isnan(dt) | np.isnan(drh),
        np.nan,
        np.where((dt == 0.0) | (drh == 0.0), 0.0, np.where(np.sign(dt) == np.sign(drh), 1.0, -1.0)),
    )
    p_rn = result_data["pressure_rate_norm"]
    t_rn = result_data["temperature_rate_norm"]
    result_data["p_t_step_diff"] = p_rn - t_rn
    result_data["p_t_step_abs_ratio"] = np.abs(p_rn) / (np.abs(t_rn) + 1.0)
    t_vals = result_data["temperature"]
    rh_vals = result_data["humidity"]
    result_data["dew_point_spread"] = np.where(
        np.isnan(t_vals) | np.isnan(rh_vals),
        np.nan,
        t_vals - magnus_dew_point(t_vals, rh_vals),
    )
    return pd.DataFrame(result_data, index=df.index)


class StreamingFeatureExtractor:
    """Strictly causal single-reading feature extractor matching compute_features_batch."""

    def __init__(
        self,
        robust_scales: dict[Channel, dict[str, float]],
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
    ) -> None:
        self.robust_scales = robust_scales
        self.default_cfg = default_cfg
        self.channels_cfg = channels_cfg
        self.cadence = float(default_cfg["dataset"]["cadence_minutes"])
        self.max_interp = int(default_cfg["features"]["max_interpolated_gap_steps"])
        self.windows = [int(w) for w in default_cfg["features"]["windows"]]
        self.pers_windows = [int(w) for w in default_cfg["features"]["persistence_windows"]]
        self.slope_windows = [int(w) for w in default_cfg["features"]["slope_windows"]]
        self.tend_steps = int(default_cfg["features"]["pressure_tendency_steps"])
        self.max_buf = max(
            max(self.windows),
            max(self.pers_windows),
            max(self.slope_windows),
            self.tend_steps + 1,
        )

        self._buffers: dict[Channel, deque[float]] = {
            ch: deque(maxlen=self.max_buf) for ch in CHANNELS
        }
        self._run_len: dict[Channel, float] = {ch: 0.0 for ch in CHANNELS}
        self._prev_val: dict[Channel, float | None] = {ch: None for ch in CHANNELS}
        self._prev_ts: datetime | None = None
        self._prev_observed_ts: datetime | None = None

    def reset_segment(self) -> None:
        for ch in CHANNELS:
            self._buffers[ch].clear()
            self._run_len[ch] = 0.0
            self._prev_val[ch] = None

    def update(self, reading: Reading) -> dict[str, float]:
        vals = {ch: reading.values.get(ch) for ch in CHANNELS}
        any_missing = any(vals[ch] is None or np.isnan(vals[ch]) for ch in CHANNELS)

        if any_missing:
            self.reset_segment()
            self._prev_ts = reading.t
            out = {c: np.nan for c in get_feature_columns(self.default_cfg)}
            out.update(self._time_enc(reading.t))
            out["minutes_since_prev"] = np.nan
            out["flag_replay"] = 1.0 if "replay" in reading.flags else 0.0
            out["flag_imputed"] = 1.0 if "imputed" in reading.flags else 0.0
            return out

        if self._prev_ts is not None:
            gap_min = (reading.t - self._prev_ts).total_seconds() / 60.0
            if gap_min > self.cadence * (self.max_interp + 1) + 1e-6:
                self.reset_segment()

        if "imputed" in reading.flags or self._prev_observed_ts is None:
            minutes_since_prev = self.cadence
        else:
            minutes_since_prev = (reading.t - self._prev_observed_ts).total_seconds() / 60.0

        if "imputed" not in reading.flags:
            self._prev_observed_ts = reading.t
        self._prev_ts = reading.t

        feat: dict[str, float] = {}
        for ch in CHANNELS:
            v = float(vals[ch])  # type: ignore[arg-type]
            res = float(self.channels_cfg["channels"][ch]["resolution"])
            buf = self._buffers[ch]
            prev = self._prev_val[ch]

            if prev is None:
                diff_1 = np.nan
                abs_step = np.nan
                self._run_len[ch] = 1.0
            else:
                diff_1 = v - prev
                abs_step = abs(diff_1)
                self._run_len[ch] = self._run_len[ch] + 1.0 if abs_step < 0.5 * res else 1.0

            buf.append(v)
            self._prev_val[ch] = v
            arr = np.fromiter(buf, dtype=np.float64)

            feat[ch] = v
            feat[f"{ch}_diff_1"] = diff_1
            feat[f"{ch}_abs_step"] = abs_step
            feat[f"{ch}_run_length"] = self._run_len[ch]

            for w in self.windows:
                sub = arr[-w:]
                feat[f"{ch}_mean_{w}"] = float(np.mean(sub))
                feat[f"{ch}_std_{w}"] = float(np.std(sub, ddof=0))
                feat[f"{ch}_range_{w}"] = float(np.max(sub) - np.min(sub))

            for w in self.pers_windows:
                sub_q = np.round(arr[-w:] / res).astype(np.int64)
                feat[f"{ch}_unique_{w}"] = float(len(np.unique(sub_q)))

            w_vf = self.pers_windows[0]
            if len(arr) <= 1:
                feat[f"{ch}_var_floor_flag"] = 0.0
            else:
                feat[f"{ch}_var_floor_flag"] = (
                    1.0 if float(np.std(arr[-w_vf:], ddof=0)) <= res else 0.0
                )

            for w in self.slope_windows:
                feat[f"{ch}_slope_{w}"] = _ols_slope_1d(arr[-w:])

            step_scale = float(self.robust_scales[ch]["step_scale"])
            feat[f"{ch}_rate_norm"] = diff_1 / step_scale if not np.isnan(diff_1) else np.nan

        p_buf = self._buffers["pressure"]
        feat["pressure_tendency_3h"] = (
            p_buf[-1] - p_buf[-(self.tend_steps + 1)] if len(p_buf) > self.tend_steps else np.nan
        )

        feat.update(self._time_enc(reading.t))
        dt = feat["temperature_diff_1"]
        drh = feat["humidity_diff_1"]
        if np.isnan(dt) or np.isnan(drh):
            feat["temp_rh_step_sign_agree"] = np.nan
        elif dt == 0.0 or drh == 0.0:
            feat["temp_rh_step_sign_agree"] = 0.0
        else:
            feat["temp_rh_step_sign_agree"] = 1.0 if (dt > 0) == (drh > 0) else -1.0

        p_rn = feat["pressure_rate_norm"]
        t_rn = feat["temperature_rate_norm"]
        feat["p_t_step_diff"] = p_rn - t_rn
        feat["p_t_step_abs_ratio"] = abs(p_rn) / (abs(t_rn) + 1.0)
        feat["dew_point_spread"] = feat["temperature"] - float(
            magnus_dew_point(feat["temperature"], feat["humidity"])
        )
        feat["minutes_since_prev"] = float(minutes_since_prev)
        feat["flag_replay"] = 1.0 if "replay" in reading.flags else 0.0
        feat["flag_imputed"] = 1.0 if "imputed" in reading.flags else 0.0
        return feat

    @staticmethod
    def _time_enc(t: datetime) -> dict[str, float]:
        hour_frac = t.hour + t.minute / 60.0
        doy = float(t.timetuple().tm_yday)
        hour_ang = 2.0 * np.pi * hour_frac / 24.0
        doy_ang = 2.0 * np.pi * (doy - 1.0) / 365.25
        return {
            "hour_sin": float(np.sin(hour_ang)),
            "hour_cos": float(np.cos(hour_ang)),
            "doy_sin": float(np.sin(doy_ang)),
            "doy_cos": float(np.cos(doy_ang)),
        }
