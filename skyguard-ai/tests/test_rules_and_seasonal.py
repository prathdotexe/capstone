"""Phase 4 & 5 tests: Detector 1 rules and Detector 2 seasonal residual + freeze."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from skyguard.config import load_configs
from skyguard.detectors.rules import RulesDetector, RulesThresholds
from skyguard.detectors.seasonal import SeasonalResidualDetector
from skyguard.types import CHANNELS, History, Reading


def test_rules_detector_checks() -> None:
    thr = RulesThresholds(
        step_limits={"temperature": 2.0, "pressure": 2.0, "humidity": 10.0},
        persistence_steps={"temperature": 4, "pressure": 4, "humidity": 4},
        physical_ranges={
            "temperature": (-40.0, 50.0),
            "pressure": (850.0, 1080.0),
            "humidity": (0.0, 100.0),
        },
        resolutions={"temperature": 0.01, "pressure": 0.01, "humidity": 0.01},
        humidity_saturation_floor=99.5,
        cadence_minutes=10.0,
    )
    det = RulesDetector(thr)
    tz = timezone(timedelta(hours=1))
    t0 = datetime(2014, 1, 1, 0, 0, tzinfo=tz)
    readings = [
        Reading(t=t0, values={"temperature": 10.0, "pressure": 1000.0, "humidity": 60.0}),
        Reading(t=t0 + timedelta(minutes=10), values={"temperature": 15.0, "pressure": 1000.0, "humidity": 60.0}),
    ]
    det.update(readings[0], History(readings, 0))
    outs = {o.channel: o for o in det.update(readings[1], History(readings, 1))}
    assert outs["temperature"].reason_code == "STEP_LIMIT"
    assert outs["temperature"].score >= 2.0

    # Frozen persistence trigger
    det.reset_state()
    frozen_rs = [
        Reading(
            t=t0 + timedelta(minutes=10 * i),
            values={"temperature": 10.0, "pressure": 1000.0, "humidity": 60.0},
        )
        for i in range(5)
    ]
    last_outs = {}
    for i, r in enumerate(frozen_rs):
        last_outs = {o.channel: o for o in det.update(r, History(frozen_rs, i))}
    assert last_outs["temperature"].reason_code == "PERSISTENCE"
    assert last_outs["temperature"].score >= 1.0


def test_seasonal_fit_and_freeze() -> None:
    default_cfg, channels_cfg = load_configs()
    tz = timezone(timedelta(hours=1))
    idx = pd.date_range("2012-01-01 00:00:00", periods=400, freq="10min", tz=tz)
    df = pd.DataFrame(
        {
            "ts": idx,
            "temperature": 5.0 + 3.0 * np.sin(2.0 * np.pi * idx.hour / 24.0),
            "pressure": np.full(len(idx), 1010.0),
            "humidity": np.full(len(idx), 70.0),
            "split": "train",
            "exclude_from_fit": False,
            "segment_id": 0,
        }
    )
    det = SeasonalResidualDetector.fit(df, default_cfg, channels_cfg)
    r1 = Reading(
        t=datetime(2014, 1, 1, 12, 0, tzinfo=tz),
        values={"temperature": 5.0, "pressure": 1010.0, "humidity": 70.0},
    )
    det.update(r1, History([r1], 0))
    offset_before = det.online_offset["temperature"]
    det.set_frozen("temperature", True)
    r2 = Reading(
        t=datetime(2014, 1, 1, 12, 10, tzinfo=tz),
        values={"temperature": 25.0, "pressure": 1010.0, "humidity": 70.0},
    )
    outs = {o.channel: o for o in det.update(r2, History([r1, r2], 1))}
    assert det.online_offset["temperature"] == offset_before
    assert outs["temperature"].score > 5.0
    assert all(ch in outs for ch in CHANNELS)
