"""Reproducible, logged, non-overlapping fault injection on clean stretches (Spec Section 11)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skyguard.types import CHANNELS, Channel

FAULT_TYPES: tuple[str, ...] = ("spike", "frozen", "drift", "gap", "replay")


@dataclass
class FaultEvent:
    event_id: str
    fault_type: str
    channel: Channel
    start_idx: int
    end_idx: int  # inclusive index in split dataframe
    start_ts: str
    end_ts: str
    duration_steps: int
    magnitude: float
    rate_per_hour: float
    direction: int
    replay_offset_steps: int
    description: str


@dataclass
class ControlWindow:
    control_id: str
    channel: Channel
    start_idx: int
    end_idx: int
    start_ts: str
    end_ts: str
    duration_steps: int
    is_rapid_weather: bool


def _clean_eligible_mask(df_split: pd.DataFrame) -> np.ndarray:
    mask = (~df_split["exclude_from_fit"]).to_numpy(dtype=bool).copy()
    for bcol in ("flag_long_gap", "flag_missing", "flag_replay", "flag_sentinel", "flag_imputed"):
        if bcol in df_split.columns:
            mask &= ~df_split[bcol].to_numpy(dtype=bool)
    for ch in CHANNELS:
        mask &= ~df_split[ch].isna().to_numpy(dtype=bool)
    return mask


def generate_injection_plan(
    df_split: pd.DataFrame,
    split_name: str,
    default_cfg: dict[str, Any],
    seed: int | None = None,
    events_per_type: int | None = None,
) -> dict[str, Any]:
    inj_cfg = default_cfg["injection"]
    use_seed = int(inj_cfg["seed"] if seed is None else seed)
    rng = np.random.default_rng(use_seed + (0 if split_name == "validation" else 1000))

    n_per_type = int(
        events_per_type
        if events_per_type is not None
        else (
            inj_cfg["events_per_type_val"]
            if split_name == "validation"
            else inj_cfg["events_per_type_test"]
        )
    )
    min_sep = int(inj_cfg["min_separation_steps"])
    warmup = max(int(default_cfg["splits"]["purge_gap_steps"]), 144)
    cadence_min = int(default_cfg["dataset"]["cadence_minutes"])

    clean_mask = _clean_eligible_mask(df_split)
    seg_ids = df_split["segment_id"].to_numpy()
    ts_series = df_split["ts"]
    n = len(df_split)

    occupied = np.zeros(n, dtype=bool)
    occupied[:warmup] = True
    occupied[max(0, n - 48) :] = True

    def _can_place(s: int, e: int) -> bool:
        if s < warmup or e >= n - 24:
            return False
        if not clean_mask[max(0, s - 144) : e + 1].all():
            return False
        if seg_ids[s - warmup] != seg_ids[e]:
            return False
        lo = max(0, s - min_sep)
        hi = min(n, e + min_sep + 1)
        if occupied[lo:hi].any():
            return False
        return True

    def _mark_occupied(s: int, e: int) -> None:
        occupied[s : e + 1] = True

    events: list[FaultEvent] = []
    candidate_indices = np.arange(warmup, max(warmup + 1, n - 180))

    event_counter = 0
    for ftype in FAULT_TYPES:
        placed = 0
        attempts = 0
        max_attempts = n_per_type * 400
        while placed < n_per_type and attempts < max_attempts:
            attempts += 1
            ch: Channel = CHANNELS[(placed + attempts) % len(CHANNELS)]
            s = int(rng.choice(candidate_indices))

            magnitude = 0.0
            rate_per_hour = 0.0
            direction = int(rng.choice([-1, 1]))
            replay_offset = 0

            if ftype == "spike":
                dur = int(rng.integers(inj_cfg["spike_len"][0], inj_cfg["spike_len"][1] + 1))
                mags = inj_cfg["spike_magnitudes"][ch]
                magnitude = float(mags[placed % len(mags)])
                desc = f"{direction * magnitude:+.2f} spike on {ch} for {dur} steps"
            elif ftype == "frozen":
                dur = int(rng.integers(inj_cfg["frozen_len"][0], inj_cfg["frozen_len"][1] + 1))
                desc = f"Frozen {ch} constant for {dur} steps"
            elif ftype == "drift":
                hrs = int(rng.integers(inj_cfg["drift_hours"][0], inj_cfg["drift_hours"][1] + 1))
                dur = hrs * (60 // cadence_min)
                rates = inj_cfg["drift_rates_per_hour"][ch]
                rate_per_hour = float(rates[placed % len(rates)])
                magnitude = rate_per_hour * hrs
                desc = f"{direction * rate_per_hour:+.2f}/h drift on {ch} for {hrs}h"
            elif ftype == "gap":
                dur = int(rng.integers(inj_cfg["gap_len"][0], inj_cfg["gap_len"][1] + 1))
                desc = f"Missing gap on {ch} for {dur} steps"
            else:  # replay
                dur = int(rng.integers(inj_cfg["replay_len"][0], inj_cfg["replay_len"][1] + 1))
                replay_offset = 72  # 12h earlier so diurnal phase differs
                desc = f"Replay of {replay_offset} steps earlier on {ch} for {dur} steps"

            e = s + dur - 1
            if ftype == "replay" and s - replay_offset < 0:
                continue
            if not _can_place(s, e):
                continue

            _mark_occupied(s, e)
            event_counter += 1
            events.append(
                FaultEvent(
                    event_id=f"{split_name}_{ftype}_{event_counter:03d}",
                    fault_type=ftype,
                    channel=ch,
                    start_idx=int(s),
                    end_idx=int(e),
                    start_ts=ts_series.iloc[s].isoformat(),
                    end_ts=ts_series.iloc[e].isoformat(),
                    duration_steps=int(dur),
                    magnitude=float(magnitude),
                    rate_per_hour=float(rate_per_hour),
                    direction=int(direction),
                    replay_offset_steps=int(replay_offset),
                    description=desc,
                )
            )
            placed += 1

    events.sort(key=lambda ev: ev.start_idx)

    # Select matched clean control windows (including genuine rapid-weather changes)
    controls: list[ControlWindow] = []
    temp_diff = df_split["temperature"].diff().abs().fillna(0.0).to_numpy()
    p_diff = df_split["pressure"].diff().abs().fillna(0.0).to_numpy()
    rapid_score = temp_diff / max(float(temp_diff.std()), 1e-6) + p_diff / max(
        float(p_diff.std()), 1e-6
    )
    high_weather_idx = np.argsort(rapid_score)[::-1]

    ctrl_target = len(events)
    half_target = ctrl_target // 2
    ctrl_counter = 0

    for idx in high_weather_idx:
        if len(controls) >= half_target:
            break
        s = int(idx)
        dur = 6
        e = s + dur - 1
        if not _can_place(s, e):
            continue
        _mark_occupied(s, e)
        ctrl_counter += 1
        ch = CHANNELS[ctrl_counter % len(CHANNELS)]
        controls.append(
            ControlWindow(
                control_id=f"{split_name}_ctrl_wx_{ctrl_counter:03d}",
                channel=ch,
                start_idx=s,
                end_idx=e,
                start_ts=ts_series.iloc[s].isoformat(),
                end_ts=ts_series.iloc[e].isoformat(),
                duration_steps=dur,
                is_rapid_weather=True,
            )
        )

    c_attempts = 0
    while len(controls) < ctrl_target and c_attempts < ctrl_target * 400:
        c_attempts += 1
        s = int(rng.choice(candidate_indices))
        dur = int(rng.integers(6, 18))
        e = s + dur - 1
        if not _can_place(s, e):
            continue
        _mark_occupied(s, e)
        ctrl_counter += 1
        ch = CHANNELS[ctrl_counter % len(CHANNELS)]
        controls.append(
            ControlWindow(
                control_id=f"{split_name}_ctrl_clean_{ctrl_counter:03d}",
                channel=ch,
                start_idx=s,
                end_idx=e,
                start_ts=ts_series.iloc[s].isoformat(),
                end_ts=ts_series.iloc[e].isoformat(),
                duration_steps=dur,
                is_rapid_weather=False,
            )
        )

    controls.sort(key=lambda c: c.start_idx)

    return {
        "split": split_name,
        "seed": use_seed,
        "cadence_minutes": cadence_min,
        "n_rows": int(n),
        "n_events": len(events),
        "n_controls": len(controls),
        "events": [asdict(ev) for ev in events],
        "controls": [asdict(c) for c in controls],
    }


def save_injection_plan(plan: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def load_injection_plan(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_injection_plan(
    df_split: pd.DataFrame,
    plan: dict[str, Any],
    channels_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    df_out = df_split.copy().reset_index(drop=True)
    cadence_hours = float(plan.get("cadence_minutes", 10)) / 60.0

    for ev in plan["events"]:
        s = int(ev["start_idx"])
        e = int(ev["end_idx"])
        ch = str(ev["channel"])
        ftype = str(ev["fault_type"])
        direction = int(ev["direction"])
        dur = e - s + 1

        if ftype == "spike":
            mag = float(ev["magnitude"])
            vals = df_out[ch].iloc[s : e + 1].to_numpy(dtype=np.float64) + direction * mag
            df_out.iloc[s : e + 1, df_out.columns.get_loc(ch)] = vals
        elif ftype == "frozen":
            anchor = float(df_out[ch].iloc[s])
            df_out.iloc[s : e + 1, df_out.columns.get_loc(ch)] = anchor
        elif ftype == "drift":
            rate = float(ev["rate_per_hour"])
            ramp = np.arange(1, dur + 1, dtype=np.float64) * cadence_hours * rate * direction
            vals = df_out[ch].iloc[s : e + 1].to_numpy(dtype=np.float64) + ramp
            df_out.iloc[s : e + 1, df_out.columns.get_loc(ch)] = vals
        elif ftype == "gap":
            df_out.iloc[s : e + 1, df_out.columns.get_loc(ch)] = np.nan
        elif ftype == "replay":
            offset = int(ev["replay_offset_steps"])
            src = df_out[ch].iloc[s - offset : e + 1 - offset].to_numpy(dtype=np.float64)
            df_out.iloc[s : e + 1, df_out.columns.get_loc(ch)] = src
            if "flag_replay" in df_out.columns:
                df_out.iloc[s : e + 1, df_out.columns.get_loc("flag_replay")] = True

    if channels_cfg is not None:
        for ch in CHANNELS:
            if ch in channels_cfg.get("channels", {}):
                # Keep injected spikes out-of-range intact so range rule tests & eval work
                pass

    return df_out
