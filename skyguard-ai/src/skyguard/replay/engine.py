"""Causal replay generator and interactive step-by-step SkyGuard AI streaming engine."""

from __future__ import annotations

import json
import math
import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from skyguard.config import load_configs, project_root
from skyguard.detectors.iforest import IsolationForestDetector
from skyguard.detectors.rules import RulesDetector
from skyguard.detectors.seasonal import SeasonalResidualDetector
from skyguard.eval.injection import apply_injection_plan, load_injection_plan
from skyguard.explain.explainer import explain
from skyguard.fusion.incident_manager import IncidentManager, StepSignal
from skyguard.fusion.scoring import (
    EmpiricalAnomalyScorer,
    FaultConfidenceModel,
    load_raw_detector_scales,
)
from skyguard.types import CHANNELS, Channel, History, Incident, Reading

SCENARIO_PRESETS: dict[str, dict[str, str]] = {
    "Real 2011-06-06 pressure fault": {
        "key": "real_pressure_fault_2011",
        "start": "2011-06-05 18:00:00",
        "end": "2011-06-07 06:00:00",
        "description": "True station pressure dropout (p down to 913.6 mbar) excluded from all model fits.",
        "source": "clean",
    },
    "Genuine RH=100% saturation plateau (2013-11-22)": {
        "key": "rh_saturation_plateau_2013",
        "start": "2013-11-22 00:00:00",
        "end": "2013-11-24 12:00:00",
        "description": "239-step real fog plateau at RH=100%; tests control retention vs. false persistence alarm.",
        "source": "clean",
    },
    "Convective summer cooling episode (2015-07-05)": {
        "key": "convective_cooling_2015",
        "start": "2015-07-04 12:00:00",
        "end": "2015-07-06 12:00:00",
        "description": "Rapid thunderstorm cooling on T, P, and RH simultaneously (real weather, not a fault).",
        "source": "clean",
    },
    "Test split injected fault showcase (2016-01)": {
        "key": "test_injected_showcase_2016",
        "start": "2016-01-08 00:00:00",
        "end": "2016-01-20 00:00:00",
        "description": "Frozen 2016 test week with seeded replay, spike, and frozen-sensor fault injections.",
        "source": "test_faulted",
    },
}


def replay(
    df: pd.DataFrame,
    speed: float = 1.0,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    realtime_sleep: bool = False,
) -> Iterator[Reading]:
    """Yield causal Reading objects step-by-step within [start, end] with optional wall-clock pacing."""
    work = df
    tz = work["ts"].dt.tz if len(work) > 0 else None
    if start is not None:
        ts_start = pd.Timestamp(start)
        if tz is not None and ts_start.tzinfo is None:
            ts_start = ts_start.tz_localize(tz)
        work = work[work["ts"] >= ts_start]
    if end is not None:
        ts_end = pd.Timestamp(end)
        if tz is not None and ts_end.tzinfo is None:
            ts_end = ts_end.tz_localize(tz)
        work = work[work["ts"] <= ts_end]

    cadence_sec = 600.0
    sleep_sec = max(0.0, cadence_sec / max(speed, 1e-6)) if realtime_sleep and speed > 0 else 0.0

    for _, row in work.iterrows():
        flags: set[str] = set()
        if bool(row.get("flag_replay", False)):
            flags.add("replay")
        if bool(row.get("flag_missing", False)):
            flags.add("missing")
        if bool(row.get("flag_out_of_order", False)):
            flags.add("out_of_order")
        if bool(row.get("flag_imputed", False)):
            flags.add("imputed")

        values = {
            ch: (None if pd.isna(row[ch]) else float(row[ch]))
            for ch in CHANNELS
        }
        yield Reading(
            t=row["ts"].to_pydatetime(),
            values=values,
            flags=flags,
            dew_point=(
                None
                if "dew_point" not in row or pd.isna(row["dew_point"])
                else float(row["dew_point"])
            ),
        )
        if sleep_sec > 0.0:
            time.sleep(min(sleep_sec, 1.0))


@dataclass
class LiveStepRecord:
    t: str
    values: dict[Channel, float | None]
    forecast_low: dict[Channel, float]
    forecast_mid: dict[Channel, float]
    forecast_high: dict[Channel, float]
    anomaly_score: dict[Channel, float]
    rule_reason: dict[Channel, str]
    opened_incidents: list[dict[str, Any]] = field(default_factory=list)


class LiveSkyGuardEngine:
    """Real-time causal step engine supporting mode switching, budget selection, and live injections."""

    def __init__(
        self,
        root: Path | None = None,
        mode: str = "full_system",
        budget_per_1000h: float = 0.5,
    ) -> None:
        self.root = root or project_root()
        self.default_cfg, self.channels_cfg = load_configs(
            self.root / "configs" / "default.yaml",
            self.root / "configs" / "channels.yaml",
        )
        self.mode = mode if mode in ("full_system", "rules_only") else "full_system"
        self.budget_key = str(float(budget_per_1000h))

        with (self.root / "models" / "robust_scales.json").open("r", encoding="utf-8") as f:
            self.robust_scales = json.load(f)
        self.rules_det = RulesDetector.load(self.root / "models" / "rules_thresholds.json")
        self.seasonal_det = SeasonalResidualDetector.load(self.root / "models" / "seasonal_model.json")
        self.iforest_full = IsolationForestDetector.load(self.root / "models" / "iforest_full.pkl")
        self.raw_scales = load_raw_detector_scales(self.root / "models" / "raw_detector_scales.json")
        self.conf_model = FaultConfidenceModel.load(self.root / "models" / "confidence_model.pkl")

        with (self.root / "models" / "eval_calibration_bundle.pkl").open("rb") as f:
            bundle = pickle.load(f)
        self.scorers: dict[str, EmpiricalAnomalyScorer] = bundle["scorers"]
        self.calibrated_thresholds: dict[str, dict[str, float]] = bundle["calibrated_thresholds"]

        self._scorer = self.scorers[self.mode]
        self._threshold = float(self.calibrated_thresholds[self.mode][self.budget_key])

        self._history_buf: deque[Reading] = deque(maxlen=256)
        self._step_count = 0
        self.manager = IncidentManager(
            threshold=self._threshold,
            default_cfg=self.default_cfg,
            confidence_model=self.conf_model,
            on_freeze_change=self.seasonal_det.set_frozen if self.mode == "full_system" else None,
            provisional_revision_enabled=self.mode == "full_system",
            freeze_enabled=self.mode == "full_system",
        )
        self.records: list[LiveStepRecord] = []
        self._live_injections: dict[Channel, deque[tuple[str, float]]] = {
            ch: deque() for ch in CHANNELS
        }

    def reconfigure(self, mode: str, budget_per_1000h: float) -> None:
        self.mode = mode if mode in ("full_system", "rules_only") else "full_system"
        self.budget_key = str(float(budget_per_1000h))
        self._scorer = self.scorers[self.mode]
        self._threshold = float(self.calibrated_thresholds[self.mode][self.budget_key])
        self.reset()

    def reset(self) -> None:
        self.rules_det.reset_state()
        self.seasonal_det.reset_state()
        self.iforest_full.reset_state()
        self._history_buf.clear()
        self._step_count = 0
        self.records.clear()
        for ch in CHANNELS:
            self._live_injections[ch].clear()
        self.manager = IncidentManager(
            threshold=self._threshold,
            default_cfg=self.default_cfg,
            confidence_model=self.conf_model,
            on_freeze_change=self.seasonal_det.set_frozen if self.mode == "full_system" else None,
            provisional_revision_enabled=self.mode == "full_system",
            freeze_enabled=self.mode == "full_system",
        )

    def schedule_spike(self, channel: Channel, magnitude: float = 8.0, steps: int = 2) -> None:
        for _ in range(max(1, steps)):
            self._live_injections[channel].append(("add", float(magnitude)))

    def schedule_freeze(self, channel: Channel, steps: int = 16) -> None:
        last_val = None
        for r in reversed(self._history_buf):
            if r.values.get(channel) is not None:
                last_val = float(r.values[channel])  # type: ignore[arg-type]
                break
        if last_val is None:
            last_val = {"temperature": 12.0, "pressure": 990.0, "humidity": 75.0}[channel]
        for _ in range(max(1, steps)):
            self._live_injections[channel].append(("set", last_val))

    def schedule_drift(self, channel: Channel, rate_per_step: float = 0.25, steps: int = 36) -> None:
        for k in range(1, max(1, steps) + 1):
            self._live_injections[channel].append(("add", float(rate_per_step * k)))

    def _apply_live_perturbations(self, reading: Reading) -> Reading:
        vals = dict(reading.values)
        for ch in CHANNELS:
            if self._live_injections[ch]:
                op, arg = self._live_injections[ch].popleft()
                cur = vals.get(ch)
                if cur is not None:
                    vals[ch] = (cur + arg) if op == "add" else arg
                elif op == "set":
                    vals[ch] = arg
        return Reading(
            t=reading.t,
            values=vals,
            flags=set(reading.flags),
            dew_point=reading.dew_point,
        )

    def step(
        self,
        raw_reading: Reading,
        precomputed_lstm: dict[Channel, tuple[float, float, float, float, float]] | None = None,
    ) -> LiveStepRecord:
        """Advance causal pipeline by exactly one Reading."""
        reading = self._apply_live_perturbations(raw_reading)
        self._history_buf.append(reading)
        hist = History(list(self._history_buf), len(self._history_buf) - 1)
        self._step_count += 1

        rules_outs = {o.channel: o for o in self.rules_det.update(reading, hist)}
        seas_outs = {o.channel: o for o in self.seasonal_det.update(reading, hist)}
        if_outs = {o.channel: o for o in self.iforest_full.update(reading, hist)}

        if_raw = float(if_outs["temperature"].score)
        i_med = float(self.raw_scales["iforest"]["median"])
        i_mad = float(max(self.raw_scales["iforest"]["mad_scale"], 0.1))
        if_norm = math.log1p(max(0.0, (if_raw - i_med) / i_mad))

        s_med = float(self.raw_scales["seasonal"]["median"])
        s_mad = float(max(self.raw_scales["seasonal"]["mad_scale"], 0.1))
        l_med = float(self.raw_scales["lstm"]["median"])
        l_mad = float(max(self.raw_scales["lstm"]["mad_scale"], 0.1))

        # When precomputed LSTM bands are provided and no live injection is active on channel, use them;
        # otherwise use causal Seasonal + IForest weights transparently.
        has_lstm = precomputed_lstm is not None and not any(
            self._live_injections[c] for c in CHANNELS
        )
        if self.mode == "rules_only":
            weights = {"seasonal": 0.0, "iforest": 0.0, "lstm": 0.0}
            rules_w = 1.0
        elif has_lstm:
            weights = dict(self.default_cfg["fusion"]["weights"])
            rules_w = 0.20
        else:
            weights = dict(self.default_cfg["fusion"]["weights_no_lstm"])
            rules_w = 0.20

        w_s = float(weights.get("seasonal", 0.0))
        w_i = float(weights.get("iforest", 0.0))
        w_l = float(weights.get("lstm", 0.0))

        sigs: dict[Channel, StepSignal] = {}
        f_low: dict[Channel, float] = {}
        f_mid: dict[Channel, float] = {}
        f_high: dict[Channel, float] = {}
        anom_scores: dict[Channel, float] = {}
        reasons: dict[Channel, str] = {}

        seas_z = {ch: float(seas_outs[ch].score) for ch in CHANNELS}

        for ch in CHANNELS:
            r_out = rules_outs[ch]
            s_out = seas_outs[ch]
            r_sc = float(r_out.score)
            reasons[ch] = r_out.reason_code

            if precomputed_lstm is not None and ch in precomputed_lstm and has_lstm:
                ls_f, ls_w, l_lo, l_m, l_hi = precomputed_lstm[ch]
            else:
                ls_f, ls_w = 0.0, 0.0
                l_lo = float(s_out.forecast_low or 0.0)
                l_m = float(s_out.forecast_mid or 0.0)
                l_hi = float(s_out.forecast_high or 0.0)

            if self.mode == "rules_only":
                raw_v = r_sc
                f_lo = float(r_out.forecast_low or l_lo)
                f_m = float(r_out.forecast_mid or l_m)
                f_hi = float(r_out.forecast_high or l_hi)
            else:
                sn = math.log1p(max(0.0, (seas_z[ch] - s_med) / s_mad))
                ln = math.log1p(max(0.0, (ls_f - l_med) / l_mad)) if w_l > 0 else 0.0
                r_pos = max(0.0, r_sc)
                r_boost = 4.5 * (r_pos - 0.95) if r_pos > 0.95 else 0.0
                raw_v = w_s * sn + w_i * if_norm + w_l * ln + rules_w * r_pos + r_boost
                if has_lstm and not math.isnan(l_lo):
                    f_lo, f_m, f_hi = l_lo, l_m, l_hi
                else:
                    f_lo = float(s_out.forecast_low or 0.0)
                    f_m = float(s_out.forecast_mid or 0.0)
                    f_hi = float(s_out.forecast_high or 0.0)

            anom = float(self._scorer.transform_scalar(raw_v))
            f_low[ch] = f_lo
            f_mid[ch] = f_m
            f_high[ch] = f_hi
            anom_scores[ch] = anom

            measured = float(reading.values[ch]) if reading.values.get(ch) is not None else f_m
            dev_nat = measured - f_m
            dev_z = abs(dev_nat) / max(float(self.robust_scales[ch]["value_scale"]), 1e-3)
            comp_z = max(seas_z[c] for c in CHANNELS if c != ch)
            shrink = (ls_w - ls_f) / max(ls_w, 1e-6) if ls_w > 0 else 0.0

            sigs[ch] = StepSignal(
                t=reading.t,
                channel=ch,
                measured=measured,
                anomaly_score=anom,
                forecast_low=f_lo,
                forecast_high=f_hi,
                forecast_mid=f_m,
                seasonal_z=seas_z[ch],
                lstm_full=ls_f,
                lstm_withheld=ls_w,
                rule_score=r_sc,
                rule_reason=r_out.reason_code,
                deviation_native=float(dev_nat),
                deviation_z=float(dev_z),
                companion_max_z=float(comp_z),
                companion_shrinkage=float(shrink),
            )

        updated = self.manager.step(sigs)
        rec = LiveStepRecord(
            t=reading.t.isoformat(),
            values=dict(reading.values),
            forecast_low=f_low,
            forecast_mid=f_mid,
            forecast_high=f_high,
            anomaly_score=anom_scores,
            rule_reason=reasons,
            opened_incidents=[explain(inc) for inc in updated if inc.duration_reports == 1],
        )
        self.records.append(rec)
        return rec

    def get_incidents(self) -> list[Incident]:
        return list(self.manager.history)


def load_scenario_dataframe(preset_name: str, root: Path | None = None) -> pd.DataFrame:
    """Load clean or seeded-faulted scenario slice without touching future test data unnecessarily."""
    r = root or project_root()
    preset = SCENARIO_PRESETS[preset_name]
    default_cfg, channels_cfg = load_configs(
        r / "configs" / "default.yaml",
        r / "configs" / "channels.yaml",
    )
    df_clean = pd.read_parquet(r / "data" / "processed" / "jena_clean.parquet")
    tz = df_clean["ts"].dt.tz

    if preset["source"] == "test_faulted":
        seed = int(default_cfg["injection"]["seed"])
        plan = load_injection_plan(r / "data" / "injections" / f"test_{seed}.json")
        df_split = df_clean[df_clean["split"] == "test"].reset_index(drop=True)
        df_src = apply_injection_plan(df_split, plan, channels_cfg)
    else:
        df_src = df_clean

    ws = pd.Timestamp(preset["start"]).tz_localize(tz)
    we = pd.Timestamp(preset["end"]).tz_localize(tz)
    return df_src[(df_src["ts"] >= ws) & (df_src["ts"] <= we)].reset_index(drop=True)


def load_scenario_lstm_map(
    preset_name: str,
    root: Path | None = None,
) -> dict[str, dict[Channel, tuple[float, float, float, float, float]]]:
    """Return {iso_ts: {ch: (score_full, score_wh, low, mid, high)}} aligned with precomputed LSTM files."""
    r = root or project_root()
    proc = r / "data" / "processed"
    df_clean = pd.read_parquet(proc / "jena_clean.parquet")
    tz = df_clean["ts"].dt.tz
    key = SCENARIO_PRESETS[preset_name]["key"]

    win_defs = {
        "real_pressure_fault_2011": ("2011-06-05 12:00:00", "2011-06-07 12:00:00", "lstm_scores_nat_0.parquet"),
        "rh_saturation_plateau_2013": ("2013-11-21 12:00:00", "2013-11-25 00:00:00", "lstm_scores_nat_1.parquet"),
        "convective_cooling_2015": ("2015-07-04 00:00:00", "2015-07-06 23:50:00", "lstm_scores_nat_2.parquet"),
    }
    if key in win_defs:
        ws_s, we_s, fname = win_defs[key]
        ws = pd.Timestamp(ws_s).tz_localize(tz)
        we = pd.Timestamp(we_s).tz_localize(tz)
        sub_ts = df_clean.loc[(df_clean["ts"] >= ws) & (df_clean["ts"] <= we), "ts"].reset_index(drop=True)
        lstm_df = pd.read_parquet(proc / fname)
    elif key == "test_injected_showcase_2016":
        sub_ts = df_clean.loc[df_clean["split"] == "test", "ts"].reset_index(drop=True)
        lstm_df = pd.read_parquet(proc / "lstm_scores_test_fault.parquet")
    else:
        return {}

    n = min(len(sub_ts), len(lstm_df))
    out: dict[str, dict[Channel, tuple[float, float, float, float, float]]] = {}
    ts_isos = [sub_ts.iloc[i].to_pydatetime().isoformat() for i in range(n)]
    cols_ch = {
        ch: (
            lstm_df[f"lstm_score_{ch}"].to_numpy(dtype=np.float64),
            lstm_df[f"lstm_score_withheld_{ch}"].to_numpy(dtype=np.float64),
            lstm_df[f"lstm_low_{ch}"].to_numpy(dtype=np.float64),
            lstm_df[f"lstm_mid_{ch}"].to_numpy(dtype=np.float64),
            lstm_df[f"lstm_high_{ch}"].to_numpy(dtype=np.float64),
        )
        for ch in CHANNELS
    }
    for i in range(n):
        out[ts_isos[i]] = {
            ch: (
                float(cols_ch[ch][0][i]),
                float(cols_ch[ch][1][i]),
                float(cols_ch[ch][2][i]),
                float(cols_ch[ch][3][i]),
                float(cols_ch[ch][4][i]),
            )
            for ch in CHANNELS
        }
    return out

