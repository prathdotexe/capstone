"""Detector 1: Causal physical range, step, persistence, gap, and replay rules (Spec Section 9)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skyguard.types import CHANNELS, Channel, Detector, DetectorOutput, History, Reading


@dataclass
class RulesThresholds:
    step_limits: dict[Channel, float]
    persistence_steps: dict[Channel, int]
    physical_ranges: dict[Channel, tuple[float, float]]
    resolutions: dict[Channel, float]
    humidity_saturation_floor: float
    cadence_minutes: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_limits": self.step_limits,
            "persistence_steps": self.persistence_steps,
            "physical_ranges": {k: list(v) for k, v in self.physical_ranges.items()},
            "resolutions": self.resolutions,
            "humidity_saturation_floor": self.humidity_saturation_floor,
            "cadence_minutes": self.cadence_minutes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RulesThresholds":
        return cls(
            step_limits={k: float(v) for k, v in data["step_limits"].items()},
            persistence_steps={k: int(v) for k, v in data["persistence_steps"].items()},
            physical_ranges={
                k: (float(v[0]), float(v[1])) for k, v in data["physical_ranges"].items()
            },
            resolutions={k: float(v) for k, v in data["resolutions"].items()},
            humidity_saturation_floor=float(data["humidity_saturation_floor"]),
            cadence_minutes=float(data["cadence_minutes"]),
        )


class RulesDetector(Detector):
    """Rule-based detector implementing range, step, persistence, gap, and replay checks."""

    def __init__(self, thresholds: RulesThresholds) -> None:
        self.thresholds = thresholds
        self._last_val: dict[Channel, float | None] = {ch: None for ch in CHANNELS}
        self._run_len: dict[Channel, int] = {ch: 0 for ch in CHANNELS}
        self._last_ts: datetime | None = None

    def reset_state(self) -> None:
        self._last_val = {ch: None for ch in CHANNELS}
        self._run_len = {ch: 0 for ch in CHANNELS}
        self._last_ts = None

    @classmethod
    def fit(
        cls,
        df_train: pd.DataFrame,
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
    ) -> "RulesDetector":
        clean_train = df_train[
            (df_train["split"] == "train") & (~df_train["exclude_from_fit"])
        ].copy()
        q = float(default_cfg["rules"]["step_quantile"])
        step_limits: dict[Channel, float] = {}
        physical_ranges: dict[Channel, tuple[float, float]] = {}
        resolutions: dict[Channel, float] = {}
        persistence_steps: dict[Channel, int] = {}

        same_seg = clean_train["segment_id"].diff() == 0
        for ch in CHANNELS:
            steps = clean_train[ch].diff().where(same_seg).abs().dropna()
            step_limits[ch] = float(np.quantile(steps, q))
            ch_cfg = channels_cfg["channels"][ch]
            physical_ranges[ch] = (float(ch_cfg["physical_min"]), float(ch_cfg["physical_max"]))
            resolutions[ch] = float(ch_cfg["resolution"])
            persistence_steps[ch] = int(default_cfg["rules"]["persistence_steps"][ch])

        thresholds = RulesThresholds(
            step_limits=step_limits,
            persistence_steps=persistence_steps,
            physical_ranges=physical_ranges,
            resolutions=resolutions,
            humidity_saturation_floor=float(default_cfg["rules"]["humidity_saturation_floor"]),
            cadence_minutes=float(default_cfg["dataset"]["cadence_minutes"]),
        )
        return cls(thresholds)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.thresholds.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "RulesDetector":
        with path.open("r", encoding="utf-8") as f:
            return cls(RulesThresholds.from_dict(json.load(f)))

    def update(self, reading: Reading, history: History) -> list[DetectorOutput]:
        outputs: list[DetectorOutput] = []
        is_replay = "replay" in reading.flags
        is_ooo = "out_of_order" in reading.flags or (
            self._last_ts is not None and reading.t <= self._last_ts
        )
        is_gap_flag = "missing" in reading.flags

        gap_steps = 1.0
        if self._last_ts is not None:
            dt_min = (reading.t - self._last_ts).total_seconds() / 60.0
            if dt_min > self.thresholds.cadence_minutes + 1e-6:
                gap_steps = dt_min / self.thresholds.cadence_minutes

        for ch in CHANNELS:
            val = reading.values.get(ch)
            pmin, pmax = self.thresholds.physical_ranges[ch]
            step_lim = self.thresholds.step_limits[ch]
            pers_lim = self.thresholds.persistence_steps[ch]
            res = self.thresholds.resolutions[ch]

            if val is None or np.isnan(val) or is_gap_flag:
                self._last_val[ch] = None
                self._run_len[ch] = 0
                outputs.append(
                    DetectorOutput(
                        channel=ch,
                        score=1.5 if (is_gap_flag or val is None or np.isnan(val)) else 0.0,
                        reason_code="GAP",
                        forecast_low=pmin,
                        forecast_high=pmax,
                        metadata={"rule_hit": True, "packet_flag": "gap"},
                    )
                )
                continue

            val = float(val)
            prev = self._last_val[ch]
            if prev is None or gap_steps > 1.0 + 1e-6:
                abs_step = 0.0
                self._run_len[ch] = 1
            else:
                abs_step = abs(val - prev)
                self._run_len[ch] = self._run_len[ch] + 1 if abs_step < 0.5 * res else 1

            self._last_val[ch] = val

            if val < pmin:
                range_ratio = 1.0 + (pmin - val) / max(step_lim, res)
            elif val > pmax:
                range_ratio = 1.0 + (val - pmax) / max(step_lim, res)
            else:
                range_ratio = 0.0

            step_ratio = abs_step / max(step_lim, res)
            pers_ratio = self._run_len[ch] / float(pers_lim)
            if ch == "humidity" and val >= self.thresholds.humidity_saturation_floor:
                pers_code = "PERSISTENCE_SATURATED"
                pers_effective_ratio = min(pers_ratio, 1.05) if pers_ratio >= 1.0 else pers_ratio
            else:
                pers_code = "PERSISTENCE"
                pers_effective_ratio = pers_ratio

            packet_ratio = max(1.5, step_ratio + 0.1) if (is_replay or is_ooo) else 0.0
            candidates = [
                (range_ratio, "RANGE_LIMIT"),
                (step_ratio, "STEP_LIMIT"),
                (pers_effective_ratio, pers_code),
                (packet_ratio, "REPLAY" if is_replay else "OUT_OF_ORDER"),
            ]
            best_score, best_code = max(candidates, key=lambda x: x[0])
            rule_hit = best_score >= 1.0
            reason = best_code if rule_hit else "RULE_RATIO"

            if prev is not None and gap_steps <= 1.0 + 1e-6:
                f_low = max(pmin, prev - step_lim)
                f_high = min(pmax, prev + step_lim)
            else:
                f_low, f_high = pmin, pmax

            outputs.append(
                DetectorOutput(
                    channel=ch,
                    score=float(best_score),
                    reason_code=reason,
                    forecast_low=float(f_low),
                    forecast_high=float(f_high),
                    forecast_mid=float(prev) if prev is not None else float(val),
                    metadata={
                        "rule_hit": rule_hit,
                        "step_ratio": float(step_ratio),
                        "pers_ratio": float(pers_ratio),
                        "range_ratio": float(range_ratio),
                        "run_length": int(self._run_len[ch]),
                        "abs_step": float(abs_step),
                    },
                )
            )

        if not is_ooo:
            self._last_ts = reading.t
        return outputs
