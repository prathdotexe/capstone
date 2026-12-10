"""Phase 1 tests: core dataclasses, causal History slicing, and config loading."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from skyguard.config import load_configs
from skyguard.types import History, Reading


def test_history_causal_guard() -> None:
    t0 = datetime(2014, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    readings = [
        Reading(t=t0 + timedelta(minutes=10 * i), values={"temperature": float(i)})
        for i in range(5)
    ]
    h = History(readings, current_idx=2)
    assert len(h) == 3
    assert h[-1].values["temperature"] == 2.0
    assert len(h.tail(2)) == 2
    with pytest.raises(IndexError):
        _ = h[3]
    with pytest.raises(IndexError):
        _ = h[1:4]


def test_config_loads() -> None:
    default_cfg, channels_cfg = load_configs()
    assert default_cfg["dataset"]["cadence_minutes"] == 10
    assert channels_cfg["channels"]["temperature"]["resolution"] == 0.01
    assert channels_cfg["channels"]["pressure"]["resolution"] == 0.01
    assert channels_cfg["channels"]["humidity"]["resolution"] == 0.01
