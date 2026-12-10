"""End-to-end validation calibration, 7-ablation test runner, and natural episode evaluator."""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from loguru import logger

from skyguard.detectors.iforest import IsolationForestDetector
from skyguard.detectors.rules import RulesDetector
from skyguard.detectors.seasonal import SeasonalResidualDetector

if TYPE_CHECKING:
    from skyguard.detectors.lstm import CausalLSTMDetector
from skyguard.eval.injection import apply_injection_plan, load_injection_plan
from skyguard.eval.metrics import (
    calibrate_threshold,
    channel_score_matrix_from_dict,
    compute_calibration_curve,
    event_metrics,
)
from skyguard.features.builder import compute_features_batch
from skyguard.fusion.incident_manager import IncidentManager, StepSignal
from skyguard.fusion.scoring import (
    CONFIDENCE_FEATURE_NAMES,
    EmpiricalAnomalyScorer,
    FaultConfidenceModel,
    fit_raw_detector_scales,
    fuse_raw_scores,
    save_raw_detector_scales,
)
from skyguard.types import CHANNELS, Channel, History, Incident, Reading


@dataclass(frozen=True)
class AblationSpec:
    key: str
    label: str
    use_seasonal: bool
    use_iforest: bool
    use_lstm: bool
    cross_channel: bool
    freeze_enabled: bool
    provisional_revision: bool


ABLATIONS: list[AblationSpec] = [
    AblationSpec("rules_only", "Rules only", False, False, False, False, False, False),
    AblationSpec("rules_seasonal", "Rules + seasonal residual", True, False, False, False, True, True),
    AblationSpec("plus_iforest", "+ Isolation Forest", True, True, False, True, True, True),
    AblationSpec("full_system", "+ LSTM (Full system)", True, True, True, True, True, True),
    AblationSpec("no_cross_channel", "Without cross-channel features", True, True, True, False, True, True),
    AblationSpec("no_baseline_freeze", "Without baseline freeze", True, True, True, True, False, True),
    AblationSpec("no_provisional_rev", "Without provisional revision", True, True, True, True, True, False),
]


def _score_rules_split(df: pd.DataFrame, rules_det: RulesDetector) -> dict[str, Any]:
    rules_det.reset_state()
    n = len(df)
    scores = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    lows = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    highs = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    mids = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    reasons: dict[Channel, list[str]] = {ch: [""] * n for ch in CHANNELS}

    ts_list = df["ts"].tolist()
    t_arr = df["temperature"].to_numpy(dtype=np.float64)
    p_arr = df["pressure"].to_numpy(dtype=np.float64)
    rh_arr = df["humidity"].to_numpy(dtype=np.float64)
    rep_arr = df["flag_replay"].to_numpy(dtype=bool) if "flag_replay" in df.columns else np.zeros(n, dtype=bool)
    miss_arr = df["flag_missing"].to_numpy(dtype=bool) if "flag_missing" in df.columns else np.zeros(n, dtype=bool)
    ooo_arr = df["flag_out_of_order"].to_numpy(dtype=bool) if "flag_out_of_order" in df.columns else np.zeros(n, dtype=bool)

    empty_hist = History([], -1)
    for i in range(n):
        flags: set[str] = set()
        if rep_arr[i]:
            flags.add("replay")
        if miss_arr[i]:
            flags.add("missing")
        if ooo_arr[i]:
            flags.add("out_of_order")
        r = Reading(
            t=ts_list[i].to_pydatetime(),
            values={
                "temperature": None if np.isnan(t_arr[i]) else float(t_arr[i]),
                "pressure": None if np.isnan(p_arr[i]) else float(p_arr[i]),
                "humidity": None if np.isnan(rh_arr[i]) else float(rh_arr[i]),
            },
            flags=flags,
        )
        outs = rules_det.update(r, empty_hist)
        for o in outs:
            ch = o.channel
            scores[ch][i] = o.score
            lows[ch][i] = float(o.forecast_low if o.forecast_low is not None else 0.0)
            highs[ch][i] = float(o.forecast_high if o.forecast_high is not None else 0.0)
            mids[ch][i] = float(o.forecast_mid if o.forecast_mid is not None else 0.0)
            reasons[ch][i] = o.reason_code

    return {"scores": scores, "lows": lows, "highs": highs, "mids": mids, "reasons": reasons}


def _score_lstm_with_patch(
    df_faulted: pd.DataFrame,
    clean_lstm_df: pd.DataFrame,
    events: list[dict[str, Any]],
    lstm_det: CausalLSTMDetector,
) -> pd.DataFrame:
    """Copy clean LSTM scores and recompute only causal windows overlapping fault events."""
    out = clean_lstm_df.copy()
    n = len(df_faulted)
    w = lstm_det.window
    merged_spans: list[tuple[int, int]] = []
    for ev in events:
        s = max(0, int(ev["start_idx"]) - w - 2)
        e = min(n, int(ev["end_idx"]) + 24)
        if merged_spans and s <= merged_spans[-1][1]:
            merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
        else:
            merged_spans.append((s, e))

    for s, e in merged_spans:
        sub = df_faulted.iloc[s:e].reset_index(drop=True)
        sub_scores = lstm_det.score_dataframe(sub)
        valid_start = min(w, len(sub))
        if valid_start < len(sub):
            for col in out.columns:
                out.iloc[s + valid_start : e, out.columns.get_loc(col)] = sub_scores[col].iloc[
                    valid_start:
                ].to_numpy()
    return out


def _score_seasonal_pass(
    df: pd.DataFrame,
    seasonal_template: SeasonalResidualDetector,
) -> dict[str, dict[Channel, np.ndarray]]:
    """Fast non-frozen pass of SeasonalResidualDetector for raw scale / clean baseline estimation."""
    n = len(df)
    z_out = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    low_out = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    high_out = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    mid_out = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}

    ts_list = [t.to_pydatetime() for t in df["ts"].tolist()]
    doy_arr = df["ts"].dt.day_of_year.to_numpy(dtype=np.int32) - 1
    hour_arr = df["ts"].dt.hour.to_numpy(dtype=np.int32)
    vals = {ch: df[ch].to_numpy(dtype=np.float64) for ch in CHANNELS}
    miss_arr = (
        df["flag_missing"].to_numpy(dtype=bool)
        if "flag_missing" in df.columns
        else np.zeros(n, dtype=bool)
    )

    tables = seasonal_template.seasonal_table
    ar0 = {ch: float(seasonal_template.ar_coeffs[ch][0]) for ch in CHANNELS}
    ar1 = {ch: float(seasonal_template.ar_coeffs[ch][1]) for ch in CHANNELS}
    ar2 = {ch: float(seasonal_template.ar_coeffs[ch][2]) for ch in CHANNELS}
    base_sc = seasonal_template.base_scales
    ress = seasonal_template.resolutions
    o_alpha = seasonal_template.offset_alpha
    s_alpha = seasonal_template.scale_alpha
    band_z = seasonal_template.band_z
    gap_limit = seasonal_template.cadence_minutes * (seasonal_template.max_interp_steps + 1) + 1e-6

    offset = {ch: 0.0 for ch in CHANNELS}
    scale = {ch: float(base_sc[ch]) for ch in CHANNELS}
    h0 = {ch: 0.0 for ch in CHANNELS}
    h1 = {ch: 0.0 for ch in CHANNELS}
    h2 = {ch: 0.0 for ch in CHANNELS}
    prev_ts = None

    for i in range(n):
        t = ts_list[i]
        if prev_ts is not None and (t - prev_ts).total_seconds() / 60.0 > gap_limit:
            for ch in CHANNELS:
                h0[ch] = h1[ch] = h2[ch] = 0.0
                offset[ch] = 0.0
        prev_ts = t

        doy_i = int(doy_arr[i])
        hr_i = int(hour_arr[i])
        is_miss = bool(miss_arr[i])
        for ch in CHANNELS:
            v = float(vals[ch][i])
            clim = float(tables[ch][doy_i, hr_i])
            sc_cur = scale[ch] if scale[ch] > ress[ch] else ress[ch]
            if is_miss or np.isnan(v):
                z_out[ch][i] = 0.0
                mid_out[ch][i] = clim
                low_out[ch][i] = clim - band_z * sc_cur
                high_out[ch][i] = clim + band_z * sc_cur
            else:
                ar_pred = ar0[ch] * h0[ch] + ar1[ch] * h1[ch] + ar2[ch] * h2[ch]
                f_mid = clim + offset[ch] + ar_pred
                err = v - f_mid
                z_out[ch][i] = abs(err) / sc_cur
                mid_out[ch][i] = f_mid
                low_out[ch][i] = f_mid - band_z * sc_cur
                high_out[ch][i] = f_mid + band_z * sc_cur

                raw_res = v - (clim + offset[ch])
                h2[ch] = h1[ch]
                h1[ch] = h0[ch]
                h0[ch] = raw_res
                offset[ch] = (1.0 - o_alpha) * offset[ch] + o_alpha * (v - clim)
                cap_err = min(abs(err), 4.0 * sc_cur)
                upd_sc = (1.0 - s_alpha) * scale[ch] + s_alpha * (1.4826 * cap_err)
                floor_sc = max(ress[ch], 0.5 * base_sc[ch])
                scale[ch] = upd_sc if upd_sc > floor_sc else floor_sc

    return {"z": z_out, "low": low_out, "high": high_out, "mid": mid_out}


def _compute_ablation_raw_scores(
    spec: AblationSpec,
    rules_res: dict[str, Any],
    seasonal_z: dict[Channel, np.ndarray],
    iforest_full: np.ndarray,
    iforest_nocross: np.ndarray,
    lstm_df: pd.DataFrame,
    raw_scales: dict[str, dict[str, float]],
    default_cfg: dict[str, Any],
) -> dict[Channel, np.ndarray]:
    if not spec.use_seasonal and not spec.use_iforest and not spec.use_lstm:
        return {ch: rules_res["scores"][ch].copy() for ch in CHANNELS}

    iforest_arr = iforest_full if spec.cross_channel else iforest_nocross
    if not spec.use_iforest and not spec.use_lstm:
        weights = {"seasonal": 1.0, "iforest": 0.0, "lstm": 0.0}
        rules_w = 0.25
    elif not spec.use_lstm:
        weights = dict(default_cfg["fusion"]["weights_no_lstm"])
        rules_w = 0.20
    elif not spec.use_iforest:
        weights = dict(default_cfg["fusion"]["weights_no_iforest"])
        rules_w = 0.20
    else:
        weights = dict(default_cfg["fusion"]["weights"])
        rules_w = 0.20

    lstm_col_prefix = "lstm_score_" if spec.cross_channel else "lstm_score_withheld_"
    raw: dict[Channel, np.ndarray] = {}
    for ch in CHANNELS:
        lstm_arr = lstm_df[f"{lstm_col_prefix}{ch}"].to_numpy(dtype=np.float64)
        raw[ch] = fuse_raw_scores(
            seasonal_z=seasonal_z[ch],
            iforest_raw=iforest_arr,
            lstm_score=lstm_arr,
            scales=raw_scales,
            weights=weights,
            rules_score=rules_res["scores"][ch],
            rules_weight=rules_w,
        )
    return raw


def _run_stream_with_manager(
    df: pd.DataFrame,
    spec: AblationSpec,
    rules_res: dict[str, Any],
    iforest_full: np.ndarray,
    iforest_nocross: np.ndarray,
    lstm_df: pd.DataFrame,
    seasonal_template: SeasonalResidualDetector,
    raw_scales: dict[str, dict[str, float]],
    scorer: EmpiricalAnomalyScorer,
    threshold: float,
    default_cfg: dict[str, Any],
    robust_scales: dict[Channel, dict[str, float]],
    confidence_model: FaultConfidenceModel | None,
    precomputed_seasonal_clean: dict[str, dict[Channel, np.ndarray]] | None = None,
) -> tuple[list[Incident], dict[Channel, np.ndarray]]:
    """Run coupled causal stream (Seasonal freeze + IncidentManager) over a dataframe."""
    n = len(df)
    ts_list = [t.to_pydatetime() for t in df["ts"].tolist()]
    doy_arr = df["ts"].dt.day_of_year.to_numpy(dtype=np.int32) - 1
    hour_arr = df["ts"].dt.hour.to_numpy(dtype=np.int32)
    vals = {ch: df[ch].to_numpy(dtype=np.float64) for ch in CHANNELS}
    miss_arr = (
        df["flag_missing"].to_numpy(dtype=bool)
        if "flag_missing" in df.columns
        else np.zeros(n, dtype=bool)
    )

    iforest_arr = iforest_full if spec.cross_channel else iforest_nocross
    if not spec.use_seasonal and not spec.use_iforest and not spec.use_lstm:
        weights = {"seasonal": 0.0, "iforest": 0.0, "lstm": 0.0}
        rules_w = 1.0
    elif not spec.use_iforest and not spec.use_lstm:
        weights = {"seasonal": 1.0, "iforest": 0.0, "lstm": 0.0}
        rules_w = 0.25
    elif not spec.use_lstm:
        weights = dict(default_cfg["fusion"]["weights_no_lstm"])
        rules_w = 0.20
    elif not spec.use_iforest:
        weights = dict(default_cfg["fusion"]["weights_no_iforest"])
        rules_w = 0.20
    else:
        weights = dict(default_cfg["fusion"]["weights"])
        rules_w = 0.20

    lstm_col_prefix = "lstm_score_" if spec.cross_channel else "lstm_score_withheld_"
    lstm_scores = {
        ch: lstm_df[f"{lstm_col_prefix}{ch}"].to_numpy(dtype=np.float64) for ch in CHANNELS
    }
    lstm_wh = {ch: lstm_df[f"lstm_score_withheld_{ch}"].to_numpy(dtype=np.float64) for ch in CHANNELS}
    lstm_low = {ch: lstm_df[f"lstm_low_{ch}"].to_numpy(dtype=np.float64) for ch in CHANNELS}
    lstm_high = {ch: lstm_df[f"lstm_high_{ch}"].to_numpy(dtype=np.float64) for ch in CHANNELS}
    lstm_mid = {ch: lstm_df[f"lstm_mid_{ch}"].to_numpy(dtype=np.float64) for ch in CHANNELS}

    s_med = float(raw_scales["seasonal"]["median"])
    s_mad = float(max(raw_scales["seasonal"]["mad_scale"], 0.1))
    i_med = float(raw_scales["iforest"]["median"])
    i_mad = float(max(raw_scales["iforest"]["mad_scale"], 0.1))
    l_med = float(raw_scales["lstm"]["median"])
    l_mad = float(max(raw_scales["lstm"]["mad_scale"], 0.1))

    w_s = float(weights.get("seasonal", 0.0))
    w_i = float(weights.get("iforest", 0.0))
    w_l = float(weights.get("lstm", 0.0))

    iforest_norm_arr = (
        np.log1p(np.maximum(0.0, (iforest_arr - i_med) / i_mad)) if w_i > 0 else np.zeros(n)
    )

    # Fast path when baseline freeze is disabled and seasonal pass is precomputed
    if (not spec.freeze_enabled) and (precomputed_seasonal_clean is not None):
        seas_z = precomputed_seasonal_clean["z"]
        seas_lo = precomputed_seasonal_clean["low"]
        seas_hi = precomputed_seasonal_clean["high"]
        seas_mid = precomputed_seasonal_clean["mid"]
        raw_by_ch = _compute_ablation_raw_scores(
            spec,
            rules_res,
            seas_z,
            iforest_full,
            iforest_nocross,
            lstm_df,
            raw_scales,
            default_cfg,
        )
        anomaly_out = {
            ch: np.asarray(scorer.transform(raw_by_ch[ch]), dtype=np.float64) for ch in CHANNELS
        }
        hard_pkt = {
            ch: np.array(
                [
                    (r in ("GAP", "REPLAY", "OUT_OF_ORDER", "RANGE_LIMIT")) and (sc >= 1.0)
                    for r, sc in zip(rules_res["reasons"][ch], rules_res["scores"][ch])
                ],
                dtype=bool,
            )
            for ch in CHANNELS
        }
        any_trig = np.zeros(n, dtype=bool)
        for ch in CHANNELS:
            any_trig |= (anomaly_out[ch] >= threshold) | hard_pkt[ch]

        mgr = IncidentManager(
            threshold=threshold,
            default_cfg=default_cfg,
            confidence_model=confidence_model,
            on_freeze_change=None,
            provisional_revision_enabled=spec.provisional_revision,
            freeze_enabled=False,
        )
        for idx in range(n):
            if not any_trig[idx] and all(v is None for v in mgr._active.values()):
                for c in CHANNELS:
                    if mgr._refractory[c] > 0:
                        mgr._refractory[c] -= 1
                continue
            t = ts_list[idx]
            s_z_map = {ch: float(seas_z[ch][idx]) for ch in CHANNELS} if spec.cross_channel else {ch: 0.0 for ch in CHANNELS}
            sigs: dict[Channel, StepSignal] = {}
            for ch in CHANNELS:
                anom_sc = float(anomaly_out[ch][idx])
                measured = float(vals[ch][idx]) if not np.isnan(vals[ch][idx]) else float(seas_mid[ch][idx])
                if spec.use_lstm and not np.isnan(lstm_low[ch][idx]):
                    f_lo, f_hi, f_mid = float(lstm_low[ch][idx]), float(lstm_high[ch][idx]), float(lstm_mid[ch][idx])
                elif spec.use_seasonal:
                    f_lo, f_hi, f_mid = float(seas_lo[ch][idx]), float(seas_hi[ch][idx]), float(seas_mid[ch][idx])
                else:
                    f_lo = float(rules_res["lows"][ch][idx])
                    f_hi = float(rules_res["highs"][ch][idx])
                    f_mid = float(rules_res["mids"][ch][idx])
                dev_nat = measured - f_mid
                dev_z = abs(dev_nat) / max(float(robust_scales[ch]["value_scale"]), 1e-3)
                comp_z = max(s_z_map[c] for c in CHANNELS if c != ch) if spec.cross_channel else 0.0
                ls_f = float(lstm_scores[ch][idx]) if spec.use_lstm else 0.0
                ls_w = float(lstm_wh[ch][idx]) if spec.use_lstm else 0.0
                shrink = (ls_w - ls_f) / max(ls_w, 1e-6) if ls_w > 0 else 0.0
                sigs[ch] = StepSignal(
                    t=t,
                    channel=ch,
                    measured=measured,
                    anomaly_score=anom_sc,
                    forecast_low=f_lo,
                    forecast_high=f_hi,
                    forecast_mid=f_mid,
                    seasonal_z=float(seas_z[ch][idx]),
                    lstm_full=ls_f,
                    lstm_withheld=ls_w,
                    rule_score=float(rules_res["scores"][ch][idx]),
                    rule_reason=str(rules_res["reasons"][ch][idx]),
                    deviation_native=float(dev_nat),
                    deviation_z=float(dev_z),
                    companion_max_z=float(comp_z),
                    companion_shrinkage=float(shrink),
                )
            mgr.step(sigs)
        return mgr.history, anomaly_out

    # Coupled seasonal freeze + IncidentManager path (inlined scalar AR(3) for speed)
    frozen = {ch: False for ch in CHANNELS}

    def _on_freeze(ch: Channel, is_f: bool) -> None:
        frozen[ch] = is_f

    mgr = IncidentManager(
        threshold=threshold,
        default_cfg=default_cfg,
        confidence_model=confidence_model,
        on_freeze_change=_on_freeze,
        provisional_revision_enabled=spec.provisional_revision,
        freeze_enabled=spec.freeze_enabled,
    )

    tables = {ch: seasonal_template.seasonal_table[ch].tolist() for ch in CHANNELS}
    ar0 = {ch: float(seasonal_template.ar_coeffs[ch][0]) for ch in CHANNELS}
    ar1 = {ch: float(seasonal_template.ar_coeffs[ch][1]) for ch in CHANNELS}
    ar2 = {ch: float(seasonal_template.ar_coeffs[ch][2]) for ch in CHANNELS}
    base_sc = {ch: float(seasonal_template.base_scales[ch]) for ch in CHANNELS}
    ress = {ch: float(seasonal_template.resolutions[ch]) for ch in CHANNELS}
    o_alpha = float(seasonal_template.offset_alpha)
    s_alpha = float(seasonal_template.scale_alpha)
    band_z = float(seasonal_template.band_z)
    gap_limit_min = seasonal_template.cadence_minutes * (seasonal_template.max_interp_steps + 1) + 1e-6

    online_offset = {ch: 0.0 for ch in CHANNELS}
    online_scale = {ch: float(base_sc[ch]) for ch in CHANNELS}
    h0 = {ch: 0.0 for ch in CHANNELS}
    h1 = {ch: 0.0 for ch in CHANNELS}
    h2 = {ch: 0.0 for ch in CHANNELS}
    ts_sec_list: list[int] = (df["ts"].astype("int64").to_numpy() // 10**9).tolist()
    doy_list: list[int] = doy_arr.tolist()
    hour_list: list[int] = hour_arr.tolist()
    miss_list: list[bool] = miss_arr.tolist()
    vals_list: dict[Channel, list[float]] = {ch: vals[ch].tolist() for ch in CHANNELS}
    iforest_norm_list: list[float] = iforest_norm_arr.tolist()
    lstm_scores_list: dict[Channel, list[float]] = {ch: lstm_scores[ch].tolist() for ch in CHANNELS}

    gap_limit_sec = int(gap_limit_min * 60)
    prev_sec: int | None = None

    anomaly_out = {ch: np.zeros(n, dtype=np.float64) for ch in CHANNELS}
    anomaly_out_list: dict[Channel, list[float]] = {ch: [0.0] * n for ch in CHANNELS}
    seas_z_step: dict[Channel, float] = {ch: 0.0 for ch in CHANNELS}
    seas_lo_step: dict[Channel, float] = {ch: 0.0 for ch in CHANNELS}
    seas_hi_step: dict[Channel, float] = {ch: 0.0 for ch in CHANNELS}
    seas_mid_step: dict[Channel, float] = {ch: 0.0 for ch in CHANNELS}

    # Pre-extract rule lists for speed
    r_scores_list: dict[Channel, list[float]] = {ch: rules_res["scores"][ch].tolist() for ch in CHANNELS}
    r_reasons = rules_res["reasons"]
    r_lows = rules_res["lows"]
    r_highs = rules_res["highs"]
    r_mids = rules_res["mids"]

    is_rules_only = (not spec.use_seasonal) and (not spec.use_iforest) and (not spec.use_lstm)
    use_lstm = bool(spec.use_lstm)
    use_w_i = w_i > 0.0
    use_w_l = w_l > 0.0
    transform_scalar = scorer.transform_scalar
    floor_scs = {ch: max(ress[ch], 0.5 * base_sc[ch]) for ch in CHANNELS}
    isnan = math.isnan

    for idx in range(n):
        cur_sec = ts_sec_list[idx]
        if prev_sec is not None and (cur_sec - prev_sec) > gap_limit_sec:
            for ch in CHANNELS:
                h0[ch] = h1[ch] = h2[ch] = 0.0
                online_offset[ch] = 0.0
        prev_sec = cur_sec

        doy_i = doy_list[idx]
        hr_i = hour_list[idx]
        is_miss = miss_list[idx]

        any_active = any(v is not None for v in mgr._active.values())
        any_trigger_here = False
        if_n = iforest_norm_list[idx] if use_w_i else 0.0

        for ch in CHANNELS:
            v = vals_list[ch][idx]
            clim = tables[ch][doy_i][hr_i]
            sc_cur = online_scale[ch] if online_scale[ch] > ress[ch] else ress[ch]
            if is_miss or isnan(v):
                z_sc = 0.0
                seas_z_step[ch] = 0.0
                seas_mid_step[ch] = clim
                seas_lo_step[ch] = clim - band_z * sc_cur
                seas_hi_step[ch] = clim + band_z * sc_cur
            else:
                ar_pred = ar0[ch] * h0[ch] + ar1[ch] * h1[ch] + ar2[ch] * h2[ch]
                f_mid = clim + online_offset[ch] + ar_pred
                err = v - f_mid
                abs_err = err if err >= 0.0 else -err
                z_sc = abs_err / sc_cur
                seas_z_step[ch] = z_sc
                seas_mid_step[ch] = f_mid
                seas_lo_step[ch] = f_mid - band_z * sc_cur
                seas_hi_step[ch] = f_mid + band_z * sc_cur

                if not frozen[ch]:
                    raw_res = v - (clim + online_offset[ch])
                    h2[ch] = h1[ch]
                    h1[ch] = h0[ch]
                    h0[ch] = raw_res
                    online_offset[ch] = (1.0 - o_alpha) * online_offset[ch] + o_alpha * (v - clim)
                    cap_err = 4.0 * sc_cur
                    if abs_err < cap_err:
                        cap_err = abs_err
                    upd_sc = (1.0 - s_alpha) * online_scale[ch] + s_alpha * (1.4826 * cap_err)
                    fl_sc = floor_scs[ch]
                    online_scale[ch] = upd_sc if upd_sc > fl_sc else fl_sc

            r_sc = r_scores_list[ch][idx]
            if is_rules_only:
                raw_v = r_sc
            else:
                sn = (z_sc - s_med) / s_mad
                sn = math.log1p(sn) if sn > 0.0 else 0.0
                if use_w_l and use_lstm:
                    ln = (lstm_scores_list[ch][idx] - l_med) / l_mad
                    ln = math.log1p(ln) if ln > 0.0 else 0.0
                else:
                    ln = 0.0
                r_pos = r_sc if r_sc > 0.0 else 0.0
                r_boost = 4.5 * (r_pos - 0.95) if r_pos > 0.95 else 0.0
                raw_v = w_s * sn + w_i * if_n + w_l * ln + rules_w * r_pos + r_boost
            anom_sc = transform_scalar(raw_v)
            anomaly_out_list[ch][idx] = anom_sc
            if anom_sc >= threshold or (r_sc >= 1.0 and r_reasons[ch][idx] in ("GAP", "REPLAY", "OUT_OF_ORDER", "RANGE_LIMIT")):
                any_trigger_here = True

        if not any_active and not any_trigger_here:
            for c in CHANNELS:
                if mgr._refractory[c] > 0:
                    mgr._refractory[c] -= 1
            continue

        t = ts_list[idx]

        s_z_map = seas_z_step if spec.cross_channel else {ch: 0.0 for ch in CHANNELS}
        sigs = {}
        for ch in CHANNELS:
            v = vals_list[ch][idx]
            measured = v if not isnan(v) else seas_mid_step[ch]
            if use_lstm and not isnan(float(lstm_low[ch][idx])):
                f_lo, f_hi, f_mid = float(lstm_low[ch][idx]), float(lstm_high[ch][idx]), float(lstm_mid[ch][idx])
            elif spec.use_seasonal:
                f_lo, f_hi, f_mid = seas_lo_step[ch], seas_hi_step[ch], seas_mid_step[ch]
            else:
                f_lo = float(r_lows[ch][idx])
                f_hi = float(r_highs[ch][idx])
                f_mid = float(r_mids[ch][idx])

            dev_nat = measured - f_mid
            dev_z = abs(dev_nat) / max(float(robust_scales[ch]["value_scale"]), 1e-3)
            comp_z = max(s_z_map[c] for c in CHANNELS if c != ch) if spec.cross_channel else 0.0
            ls_f = lstm_scores_list[ch][idx] if use_lstm else 0.0
            ls_w = float(lstm_wh[ch][idx]) if use_lstm else 0.0
            shrink = (ls_w - ls_f) / max(ls_w, 1e-6) if ls_w > 0 else 0.0

            sigs[ch] = StepSignal(
                t=t,
                channel=ch,
                measured=measured,
                anomaly_score=anomaly_out_list[ch][idx],
                forecast_low=f_lo,
                forecast_high=f_hi,
                forecast_mid=f_mid,
                seasonal_z=seas_z_step[ch],
                lstm_full=ls_f,
                lstm_withheld=ls_w,
                rule_score=r_scores_list[ch][idx],
                rule_reason=str(r_reasons[ch][idx]),
                deviation_native=float(dev_nat),
                deviation_z=float(dev_z),
                companion_max_z=float(comp_z),
                companion_shrinkage=float(shrink),
            )
        mgr.step(sigs)

    for ch in CHANNELS:
        anomaly_out[ch] = np.asarray(anomaly_out_list[ch], dtype=np.float64)
    return mgr.history, anomaly_out


def _extract_window_confidence_features(
    start_idx: int,
    end_idx: int,
    target_ch: Channel,
    anomaly_map: dict[Channel, np.ndarray],
    seasonal_z: dict[Channel, np.ndarray],
    lstm_df: pd.DataFrame,
    rules_res: dict[str, Any],
) -> list[float]:
    s = max(0, int(start_idx))
    e = min(len(anomaly_map[target_ch]), int(end_idx) + 1)
    sl = slice(s, max(s + 1, e))
    anom = anomaly_map[target_ch][sl]
    sz = seasonal_z[target_ch][sl]
    lf = lstm_df[f"lstm_score_{target_ch}"].to_numpy(dtype=np.float64)[sl]
    lw = lstm_df[f"lstm_score_withheld_{target_ch}"].to_numpy(dtype=np.float64)[sl]
    comp_z = np.maximum.reduce([seasonal_z[c][sl] for c in CHANNELS if c != target_ch])
    r_sc = rules_res["scores"][target_ch][sl]
    reasons = rules_res["reasons"][target_ch][s : max(s + 1, e)]
    dur = float(max(len(anom), 1))
    max_lf = float(np.max(lf))
    max_lw = float(np.max(lw))
    shrink = (max_lw - max_lf) / max(max_lw, 1e-6) if max_lw > 0 else 0.0
    return [
        float(np.max(anom)),
        float(np.mean(anom)),
        float(np.max(sz)),
        max_lf,
        max_lw,
        float(np.max(comp_z)),
        float(shrink),
        dur,
        float(np.mean(r_sc >= 1.0)),
        float(sum(1 for r in reasons if r in ("PERSISTENCE", "PERSISTENCE_SATURATED")) / dur),
        float(sum(1 for r in reasons if r in ("STEP_LIMIT", "RANGE_LIMIT")) / dur),
        float(sum(1 for r in reasons if r in ("GAP", "REPLAY", "OUT_OF_ORDER")) / dur),
    ]


def _build_point_labels(n: int, events: list[dict[str, Any]]) -> np.ndarray:
    y = np.zeros(n, dtype=np.int32)
    for ev in events:
        y[int(ev["start_idx"]) : int(ev["end_idx"]) + 1] = 1
    return y


def _evaluate_natural_episodes(
    root: Path,
    df_clean: pd.DataFrame,
    rules_det: RulesDetector,
    seasonal_det: SeasonalResidualDetector,
    iforest_full: IsolationForestDetector,
    iforest_nocross: IsolationForestDetector,
    raw_scales: dict[str, dict[str, float]],
    scorers: dict[str, EmpiricalAnomalyScorer],
    thresholds: dict[str, dict[str, float]],
    conf_model: FaultConfidenceModel,
    robust_scales: dict[Channel, dict[str, float]],
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate real non-injected natural episodes excluded from all model fits (Spec Section 17)."""
    cadence_key = str(default_cfg["budget"]["headline_per_1000h"])
    episodes_def = [
        {
            "id": "real_pressure_fault_2011_06_06",
            "label": "Real 2011-06-06 pressure fault (p=913.6..918.5 mbar)",
            "win_start": "2011-06-05 12:00:00",
            "win_end": "2011-06-07 12:00:00",
            "ep_start": "2011-06-06 13:20:00",
            "ep_end": "2011-06-06 14:10:00",
            "expected_channel": "pressure",
            "expected_outcome": "CONFIRMED_FAULT",
        },
        {
            "id": "pinned_rh_100_2013_11_22",
            "label": "Genuine RH=100% saturation plateau (2013-11-22..24, 239 steps)",
            "win_start": "2013-11-21 12:00:00",
            "win_end": "2013-11-25 00:00:00",
            "ep_start": "2013-11-22 09:00:00",
            "ep_end": "2013-11-24 00:40:00",
            "expected_channel": "humidity",
            "expected_outcome": "RECLASSIFIED_WEATHER",
        },
        {
            "id": "rapid_cooling_2015_07",
            "label": "Genuine summer convective cooling drop (2015-07-05)",
            "win_start": "2015-07-04 00:00:00",
            "win_end": "2015-07-06 23:50:00",
            "ep_start": "2015-07-05 14:00:00",
            "ep_end": "2015-07-05 22:00:00",
            "expected_channel": "temperature",
            "expected_outcome": "WEATHER_OR_NONE",
        },
    ]

    results: list[dict[str, Any]] = []
    tz = df_clean["ts"].dt.tz
    proc = root / "data" / "processed"
    for idx_ep, ep in enumerate(episodes_def):
        ws = pd.Timestamp(ep["win_start"]).tz_localize(tz)
        we = pd.Timestamp(ep["win_end"]).tz_localize(tz)
        es = pd.Timestamp(ep["ep_start"]).tz_localize(tz)
        ee = pd.Timestamp(ep["ep_end"]).tz_localize(tz)

        sub = df_clean[(df_clean["ts"] >= ws) & (df_clean["ts"] <= we)].reset_index(drop=True)
        if len(sub) < 60:
            continue
        feats = compute_features_batch(sub, robust_scales, default_cfg, channels_cfg)
        rules_res = _score_rules_split(sub, rules_det)
        if_full = iforest_full.score_features_df(feats)
        if_nc = iforest_nocross.score_features_df(feats)
        lstm_df = pd.read_parquet(proc / f"lstm_scores_nat_{idx_ep}.parquet")

        comp_out: dict[str, Any] = {}
        for spec_key in ("rules_only", "no_baseline_freeze", "full_system"):
            spec = next(a for a in ABLATIONS if a.key == spec_key)
            incs, _ = _run_stream_with_manager(
                df=sub,
                spec=spec,
                rules_res=rules_res,
                iforest_full=if_full,
                iforest_nocross=if_nc,
                lstm_df=lstm_df,
                seasonal_template=seasonal_det,
                raw_scales=raw_scales,
                scorer=scorers[spec_key],
                threshold=thresholds[spec_key][cadence_key],
                default_cfg=default_cfg,
                robust_scales=robust_scales,
                confidence_model=conf_model,
            )
            ep_incs = [
                inc
                for inc in incs
                if (es - pd.Timedelta(minutes=30)).to_pydatetime()
                <= inc.opened_at
                <= (ee + pd.Timedelta(minutes=60)).to_pydatetime()
            ]
            comp_out[spec_key] = {
                "n_incidents_in_episode": len(ep_incs),
                "incidents": [
                    {
                        "id": inc.id,
                        "channel": inc.channel,
                        "kind": inc.kind,
                        "opened_at": inc.opened_at.isoformat(),
                        "final_state": inc.state,
                        "revisions": [r.to_state for r in inc.revisions],
                        "anomaly_score": round(inc.anomaly_score, 4),
                        "fault_confidence": round(inc.fault_confidence, 4),
                        "severity": inc.severity,
                    }
                    for inc in ep_incs
                ],
            }

        results.append({**ep, "systems": comp_out})

    return {"episodes": results}


def _load_test_inputs(
    root: Path,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
    robust_scales: dict[Channel, dict[str, float]],
    rules_det: RulesDetector,
    seasonal_det: SeasonalResidualDetector,
    iforest_full: IsolationForestDetector,
    iforest_nocross: IsolationForestDetector,
) -> dict[str, Any]:
    proc = root / "data" / "processed"
    df_clean = pd.read_parquet(proc / "jena_clean.parquet")
    feats_clean = pd.read_parquet(proc / "jena_features.parquet")
    seed = int(default_cfg["injection"]["seed"])
    test_plan = load_injection_plan(root / "data" / "injections" / f"test_{seed}.json")

    test_mask = (df_clean["split"] == "test").to_numpy()
    df_test = df_clean.loc[test_mask].reset_index(drop=True)
    feats_test = feats_clean.loc[test_mask].reset_index(drop=True)
    df_test_faulted = apply_injection_plan(df_test, test_plan, channels_cfg)
    feats_test_faulted = compute_features_batch(df_test_faulted, robust_scales, default_cfg, channels_cfg)

    return {
        "df_clean": df_clean,
        "test_plan": test_plan,
        "df_test": df_test,
        "df_test_faulted": df_test_faulted,
        "test_rules_clean": _score_rules_split(df_test, rules_det),
        "test_rules_fault": _score_rules_split(df_test_faulted, rules_det),
        "test_seas_clean": _score_seasonal_pass(df_test, seasonal_det),
        "test_seas_fault": _score_seasonal_pass(df_test_faulted, seasonal_det),
        "test_if_full_clean": iforest_full.score_features_df(feats_test),
        "test_if_nc_clean": iforest_nocross.score_features_df(feats_test),
        "test_if_full_fault": iforest_full.score_features_df(feats_test_faulted),
        "test_if_nc_fault": iforest_nocross.score_features_df(feats_test_faulted),
        "test_lstm_clean": pd.read_parquet(proc / "lstm_scores_test_clean.parquet"),
        "test_lstm_fault": pd.read_parquet(proc / "lstm_scores_test_fault.parquet"),
    }


def run_calibration_stage(
    root: Path,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run validation calibration steps 1-4 and cache bundle to models/eval_calibration_bundle.pkl."""
    proc = root / "data" / "processed"
    df_clean = pd.read_parquet(proc / "jena_clean.parquet")
    feats_clean = pd.read_parquet(proc / "jena_features.parquet")
    with (root / "models" / "robust_scales.json").open("r", encoding="utf-8") as f:
        robust_scales = json.load(f)

    rules_det = RulesDetector.load(root / "models" / "rules_thresholds.json")
    seasonal_det = SeasonalResidualDetector.load(root / "models" / "seasonal_model.json")
    iforest_full = IsolationForestDetector.load(root / "models" / "iforest_full.pkl")
    iforest_nocross = IsolationForestDetector.load(root / "models" / "iforest_nocross.pkl")

    seed = int(default_cfg["injection"]["seed"])
    val_plan = load_injection_plan(root / "data" / "injections" / f"validation_{seed}.json")

    val_mask = (df_clean["split"] == "validation").to_numpy()
    train_fit_mask = (
        (df_clean["split"] == "train")
        & (df_clean["ts"].dt.year == int(default_cfg["splits"]["fault_free_fit_year"]))
        & (~df_clean["exclude_from_fit"])
    ).to_numpy()

    df_fit_yr = df_clean.loc[train_fit_mask].reset_index(drop=True)
    feats_fit_yr = feats_clean.loc[train_fit_mask].reset_index(drop=True)
    df_val = df_clean.loc[val_mask].reset_index(drop=True)
    feats_val = feats_clean.loc[val_mask].reset_index(drop=True)

    logger.info("Step 1/5: Computing raw detector scales on fault-free fit year (2012)...")
    fit_seas = _score_seasonal_pass(df_fit_yr, seasonal_det)
    fit_if = iforest_full.score_features_df(feats_fit_yr)
    fit_lstm = pd.read_parquet(proc / "lstm_scores_fit.parquet")
    raw_scales = fit_raw_detector_scales(
        np.concatenate([fit_seas["z"][ch] for ch in CHANNELS]),
        fit_if,
        np.concatenate([fit_lstm[f"lstm_score_{ch}"].to_numpy() for ch in CHANNELS]),
    )
    save_raw_detector_scales(raw_scales, root / "models" / "raw_detector_scales.json")

    logger.info("Step 2/5: Pre-scoring validation clean & faulted splits...")
    df_val_faulted = apply_injection_plan(df_val, val_plan, channels_cfg)
    feats_val_faulted = compute_features_batch(df_val_faulted, robust_scales, default_cfg, channels_cfg)

    val_rules_clean = _score_rules_split(df_val, rules_det)
    val_rules_fault = _score_rules_split(df_val_faulted, rules_det)
    val_seas_clean = _score_seasonal_pass(df_val, seasonal_det)
    val_seas_fault = _score_seasonal_pass(df_val_faulted, seasonal_det)
    val_if_full_clean = iforest_full.score_features_df(feats_val)
    val_if_nc_clean = iforest_nocross.score_features_df(feats_val)
    val_if_full_fault = iforest_full.score_features_df(feats_val_faulted)
    val_if_nc_fault = iforest_nocross.score_features_df(feats_val_faulted)
    val_lstm_clean = pd.read_parquet(proc / "lstm_scores_val_clean.parquet")
    val_lstm_fault = pd.read_parquet(proc / "lstm_scores_val_fault.parquet")

    val_valid_mask = (
        (~df_val["exclude_from_fit"])
        & (~df_val["flag_long_gap"])
        & (~df_val["flag_missing"])
        & (~df_val["flag_replay"])
    ).to_numpy()
    cadence = float(default_cfg["dataset"]["cadence_minutes"])
    refractory = int(default_cfg["incident"]["refractory_reports"])
    budgets = [float(b) for b in default_cfg["budget"]["false_alerts_per_1000h"]]

    logger.info("Step 3/5: Fitting EmpiricalAnomalyScorer & budget thresholds on validation...")
    scorers: dict[str, EmpiricalAnomalyScorer] = {}
    calibrated_thresholds: dict[str, dict[str, float]] = {}
    calibration_meta: dict[str, Any] = {}

    for spec in ABLATIONS:
        raw_clean = _compute_ablation_raw_scores(
            spec,
            val_rules_clean,
            val_seas_clean["z"],
            val_if_full_clean,
            val_if_nc_clean,
            val_lstm_clean,
            raw_scales,
            default_cfg,
        )
        clean_flat = np.concatenate([raw_clean[ch][val_valid_mask] for ch in CHANNELS])
        scorer = EmpiricalAnomalyScorer.fit(clean_flat)
        scorers[spec.key] = scorer
        if spec.key == "full_system":
            scorer.save(root / "models" / "anomaly_scorer.npz")

        score_mat = channel_score_matrix_from_dict(
            {ch: np.asarray(scorer.transform(raw_clean[ch]), dtype=np.float64) for ch in CHANNELS}
        )
        calibrated_thresholds[spec.key] = {}
        calibration_meta[spec.key] = {}
        for b in budgets:
            cal = calibrate_threshold(
                score_mat,
                target_per_1000h=b,
                cadence_minutes=cadence,
                refractory_reports=refractory,
                valid_mask=val_valid_mask,
            )
            calibrated_thresholds[spec.key][str(b)] = float(cal["threshold"])
            calibration_meta[spec.key][str(b)] = cal

    with (root / "models" / "calibrated_thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(calibration_meta, f, indent=2)

    logger.info("Step 4/5: Fitting FaultConfidenceModel on validation faults vs matched controls...")
    full_spec = next(a for a in ABLATIONS if a.key == "full_system")
    val_raw_fault = _compute_ablation_raw_scores(
        full_spec,
        val_rules_fault,
        val_seas_fault["z"],
        val_if_full_fault,
        val_if_nc_fault,
        val_lstm_fault,
        raw_scales,
        default_cfg,
    )
    val_anom_fault = {
        ch: np.asarray(scorers["full_system"].transform(val_raw_fault[ch]), dtype=np.float64)
        for ch in CHANNELS
    }
    val_raw_clean_full = _compute_ablation_raw_scores(
        full_spec,
        val_rules_clean,
        val_seas_clean["z"],
        val_if_full_clean,
        val_if_nc_clean,
        val_lstm_clean,
        raw_scales,
        default_cfg,
    )
    val_anom_clean = {
        ch: np.asarray(scorers["full_system"].transform(val_raw_clean_full[ch]), dtype=np.float64)
        for ch in CHANNELS
    }

    X_conf_rows: list[list[float]] = []
    y_conf_rows: list[int] = []
    for ev in val_plan["events"]:
        X_conf_rows.append(
            _extract_window_confidence_features(
                ev["start_idx"],
                ev["end_idx"],
                ev["channel"],
                val_anom_fault,
                val_seas_fault["z"],
                val_lstm_fault,
                val_rules_fault,
            )
        )
        y_conf_rows.append(1)
    for ctrl in val_plan["controls"]:
        X_conf_rows.append(
            _extract_window_confidence_features(
                ctrl["start_idx"],
                ctrl["end_idx"],
                ctrl["channel"],
                val_anom_clean,
                val_seas_clean["z"],
                val_lstm_clean,
                val_rules_clean,
            )
        )
        y_conf_rows.append(0)

    conf_model = FaultConfidenceModel.fit(
        np.asarray(X_conf_rows, dtype=np.float64), np.asarray(y_conf_rows, dtype=np.int32)
    )
    conf_model.save(root / "models" / "confidence_model.pkl")

    bundle = {
        "raw_scales": raw_scales,
        "scorers": scorers,
        "calibrated_thresholds": calibrated_thresholds,
        "calibration_meta": calibration_meta,
        "conf_model": conf_model,
    }
    with (root / "models" / "eval_calibration_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)
    logger.info("Saved calibration bundle to models/eval_calibration_bundle.pkl")
    return bundle


def run_test_ablations_stage(
    root: Path,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run test confidence curve & 7 ablations at headline budget; save models/eval_ablations_partial.pkl."""
    with (root / "models" / "eval_calibration_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    with (root / "models" / "robust_scales.json").open("r", encoding="utf-8") as f:
        robust_scales = json.load(f)

    rules_det = RulesDetector.load(root / "models" / "rules_thresholds.json")
    seasonal_det = SeasonalResidualDetector.load(root / "models" / "seasonal_model.json")
    iforest_full = IsolationForestDetector.load(root / "models" / "iforest_full.pkl")
    iforest_nocross = IsolationForestDetector.load(root / "models" / "iforest_nocross.pkl")

    raw_scales = bundle["raw_scales"]
    scorers = bundle["scorers"]
    calibrated_thresholds = bundle["calibrated_thresholds"]
    conf_model = bundle["conf_model"]

    ti = _load_test_inputs(
        root, default_cfg, channels_cfg, robust_scales, rules_det, seasonal_det, iforest_full, iforest_nocross
    )
    df_test = ti["df_test"]
    df_test_faulted = ti["df_test_faulted"]
    test_plan = ti["test_plan"]

    cadence = float(default_cfg["dataset"]["cadence_minutes"])
    headline_budget = float(default_cfg["budget"]["headline_per_1000h"])
    headline_key = str(headline_budget)
    test_ts_to_idx = {t.to_pydatetime().isoformat(): i for i, t in enumerate(df_test["ts"].tolist())}
    test_station_hours = len(df_test) * cadence / 60.0
    det_win = int(default_cfg["eval"]["detection_window_reports"])
    pt_labels = _build_point_labels(len(df_test), test_plan["events"])

    full_spec = next(a for a in ABLATIONS if a.key == "full_system")
    test_raw_fault_full = _compute_ablation_raw_scores(
        full_spec,
        ti["test_rules_fault"],
        ti["test_seas_fault"]["z"],
        ti["test_if_full_fault"],
        ti["test_if_nc_fault"],
        ti["test_lstm_fault"],
        raw_scales,
        default_cfg,
    )
    test_anom_fault_full = {
        ch: np.asarray(scorers["full_system"].transform(test_raw_fault_full[ch]), dtype=np.float64)
        for ch in CHANNELS
    }
    test_raw_clean_full = _compute_ablation_raw_scores(
        full_spec,
        ti["test_rules_clean"],
        ti["test_seas_clean"]["z"],
        ti["test_if_full_clean"],
        ti["test_if_nc_clean"],
        ti["test_lstm_clean"],
        raw_scales,
        default_cfg,
    )
    test_anom_clean_full = {
        ch: np.asarray(scorers["full_system"].transform(test_raw_clean_full[ch]), dtype=np.float64)
        for ch in CHANNELS
    }
    X_test_conf, y_test_conf = [], []
    for ev in test_plan["events"]:
        X_test_conf.append(
            _extract_window_confidence_features(
                ev["start_idx"],
                ev["end_idx"],
                ev["channel"],
                test_anom_fault_full,
                ti["test_seas_fault"]["z"],
                ti["test_lstm_fault"],
                ti["test_rules_fault"],
            )
        )
        y_test_conf.append(1)
    for ctrl in test_plan["controls"]:
        X_test_conf.append(
            _extract_window_confidence_features(
                ctrl["start_idx"],
                ctrl["end_idx"],
                ctrl["channel"],
                test_anom_clean_full,
                ti["test_seas_clean"]["z"],
                ti["test_lstm_clean"],
                ti["test_rules_clean"],
            )
        )
        y_test_conf.append(0)
    p_test_conf = conf_model.predict_proba(np.asarray(X_test_conf, dtype=np.float64))
    cal_curve = compute_calibration_curve(
        np.asarray(y_test_conf), p_test_conf, n_bins=int(default_cfg["eval"]["calibration_bins"])
    )

    logger.info("Step 5a/5: Evaluating 7 ablations on frozen TEST split at headline budget...")
    ablation_results: dict[str, Any] = {}
    for spec in ABLATIONS:
        thr = calibrated_thresholds[spec.key][headline_key]
        incs, anom_map = _run_stream_with_manager(
            df=df_test_faulted,
            spec=spec,
            rules_res=ti["test_rules_fault"],
            iforest_full=ti["test_if_full_fault"],
            iforest_nocross=ti["test_if_nc_fault"],
            lstm_df=ti["test_lstm_fault"],
            seasonal_template=seasonal_det,
            raw_scales=raw_scales,
            scorer=scorers[spec.key],
            threshold=thr,
            default_cfg=default_cfg,
            robust_scales=robust_scales,
            confidence_model=conf_model,
            precomputed_seasonal_clean=ti["test_seas_fault"],
        )
        pt_scores = np.maximum.reduce([anom_map[ch] for ch in CHANNELS])
        m = event_metrics(
            events=test_plan["events"],
            controls=test_plan["controls"],
            incidents=incs,
            ts_to_idx=test_ts_to_idx,
            detection_window_reports=det_win,
            cadence_minutes=cadence,
            total_station_hours=test_station_hours,
            point_labels=pt_labels,
            point_scores=pt_scores,
        )
        clean_incs, _ = _run_stream_with_manager(
            df=df_test,
            spec=spec,
            rules_res=ti["test_rules_clean"],
            iforest_full=ti["test_if_full_clean"],
            iforest_nocross=ti["test_if_nc_clean"],
            lstm_df=ti["test_lstm_clean"],
            seasonal_template=seasonal_det,
            raw_scales=raw_scales,
            scorer=scorers[spec.key],
            threshold=thr,
            default_cfg=default_cfg,
            robust_scales=robust_scales,
            confidence_model=conf_model,
            precomputed_seasonal_clean=ti["test_seas_clean"],
        )
        m["test_clean_opened_incidents"] = len(clean_incs)
        m["test_clean_confirmed_incidents"] = sum(
            1 for inc in clean_incs if any(r.to_state == "CONFIRMED_FAULT" for r in inc.revisions)
        )
        m["test_clean_rate_opened_per_1000h"] = float(len(clean_incs) * (1000.0 / test_station_hours))
        m["test_clean_rate_confirmed_per_1000h"] = float(
            m["test_clean_confirmed_incidents"] * (1000.0 / test_station_hours)
        )
        m["label"] = spec.label
        m["threshold"] = thr
        ablation_results[spec.key] = m
        logger.info("  ablation {} recall={:.1f}%", spec.key, m["event_recall"] * 100.0)

    partial = {
        "test_station_hours": float(test_station_hours),
        "cal_curve": cal_curve,
        "ablation_results": ablation_results,
    }
    with (root / "models" / "eval_ablations_partial.pkl").open("wb") as f:
        pickle.dump(partial, f)
    logger.info("Saved ablation partial results to models/eval_ablations_partial.pkl")
    return partial


def run_test_final_stage(
    root: Path,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run remaining non-headline budget sweep points + natural episodes and return full report."""
    with (root / "models" / "eval_calibration_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    with (root / "models" / "eval_ablations_partial.pkl").open("rb") as f:
        partial = pickle.load(f)
    with (root / "models" / "robust_scales.json").open("r", encoding="utf-8") as f:
        robust_scales = json.load(f)

    rules_det = RulesDetector.load(root / "models" / "rules_thresholds.json")
    seasonal_det = SeasonalResidualDetector.load(root / "models" / "seasonal_model.json")
    iforest_full = IsolationForestDetector.load(root / "models" / "iforest_full.pkl")
    iforest_nocross = IsolationForestDetector.load(root / "models" / "iforest_nocross.pkl")

    raw_scales = bundle["raw_scales"]
    scorers = bundle["scorers"]
    calibrated_thresholds = bundle["calibrated_thresholds"]
    calibration_meta = bundle["calibration_meta"]
    conf_model = bundle["conf_model"]
    ablation_results = partial["ablation_results"]

    ti = _load_test_inputs(
        root, default_cfg, channels_cfg, robust_scales, rules_det, seasonal_det, iforest_full, iforest_nocross
    )
    df_test = ti["df_test"]
    df_test_faulted = ti["df_test_faulted"]
    test_plan = ti["test_plan"]

    cadence = float(default_cfg["dataset"]["cadence_minutes"])
    budgets = [float(b) for b in default_cfg["budget"]["false_alerts_per_1000h"]]
    headline_budget = float(default_cfg["budget"]["headline_per_1000h"])
    headline_key = str(headline_budget)
    test_ts_to_idx = {t.to_pydatetime().isoformat(): i for i, t in enumerate(df_test["ts"].tolist())}
    test_station_hours = len(df_test) * cadence / 60.0
    det_win = int(default_cfg["eval"]["detection_window_reports"])
    pt_labels = _build_point_labels(len(df_test), test_plan["events"])

    logger.info("Step 5b/5: Running budget sweep (0.25, 1.0; reusing 0.5) & natural episodes...")
    budget_sweep: dict[str, dict[str, Any]] = {}
    for b in budgets:
        bkey = str(b)
        budget_sweep[bkey] = {}
        for spec_key in ("rules_only", "full_system"):
            if bkey == headline_key and spec_key in ablation_results:
                budget_sweep[bkey][spec_key] = dict(ablation_results[spec_key])
                continue
            spec = next(a for a in ABLATIONS if a.key == spec_key)
            thr = calibrated_thresholds[spec_key][bkey]
            incs, anom_map = _run_stream_with_manager(
                df=df_test_faulted,
                spec=spec,
                rules_res=ti["test_rules_fault"],
                iforest_full=ti["test_if_full_fault"],
                iforest_nocross=ti["test_if_nc_fault"],
                lstm_df=ti["test_lstm_fault"],
                seasonal_template=seasonal_det,
                raw_scales=raw_scales,
                scorer=scorers[spec_key],
                threshold=thr,
                default_cfg=default_cfg,
                robust_scales=robust_scales,
                confidence_model=conf_model,
                precomputed_seasonal_clean=ti["test_seas_fault"],
            )
            clean_incs, _ = _run_stream_with_manager(
                df=df_test,
                spec=spec,
                rules_res=ti["test_rules_clean"],
                iforest_full=ti["test_if_full_clean"],
                iforest_nocross=ti["test_if_nc_clean"],
                lstm_df=ti["test_lstm_clean"],
                seasonal_template=seasonal_det,
                raw_scales=raw_scales,
                scorer=scorers[spec_key],
                threshold=thr,
                default_cfg=default_cfg,
                robust_scales=robust_scales,
                confidence_model=conf_model,
                precomputed_seasonal_clean=ti["test_seas_clean"],
            )
            pt_scores = np.maximum.reduce([anom_map[ch] for ch in CHANNELS])
            m = event_metrics(
                events=test_plan["events"],
                controls=test_plan["controls"],
                incidents=incs,
                ts_to_idx=test_ts_to_idx,
                detection_window_reports=det_win,
                cadence_minutes=cadence,
                total_station_hours=test_station_hours,
                point_labels=pt_labels,
                point_scores=pt_scores,
            )
            m["test_clean_rate_opened_per_1000h"] = float(
                len(clean_incs) * (1000.0 / test_station_hours)
            )
            m["test_clean_rate_confirmed_per_1000h"] = float(
                sum(
                    1
                    for inc in clean_incs
                    if any(r.to_state == "CONFIRMED_FAULT" for r in inc.revisions)
                )
                * (1000.0 / test_station_hours)
            )
            m["threshold"] = thr
            budget_sweep[bkey][spec_key] = m

    natural_report = _evaluate_natural_episodes(
        root=root,
        df_clean=ti["df_clean"],
        rules_det=rules_det,
        seasonal_det=seasonal_det,
        iforest_full=iforest_full,
        iforest_nocross=iforest_nocross,
        raw_scales=raw_scales,
        scorers=scorers,
        thresholds=calibrated_thresholds,
        conf_model=conf_model,
        robust_scales=robust_scales,
        default_cfg=default_cfg,
        channels_cfg=channels_cfg,
    )

    return {
        "headline_budget_per_1000h": headline_budget,
        "budgets_per_1000h": budgets,
        "test_station_hours": float(test_station_hours),
        "val_calibration": calibration_meta,
        "confidence_calibration_test": {
            "feature_names": CONFIDENCE_FEATURE_NAMES,
            **partial["cal_curve"],
        },
        "ablations_at_headline_budget": ablation_results,
        "budget_sweep": budget_sweep,
        "natural_episodes": natural_report,
    }


def run_full_evaluation(root: Path, default_cfg: dict[str, Any], channels_cfg: dict[str, Any]) -> dict[str, Any]:
    run_calibration_stage(root, default_cfg, channels_cfg)
    run_test_ablations_stage(root, default_cfg, channels_cfg)
    return run_test_final_stage(root, default_cfg, channels_cfg)
