"""Phase 8 tests: incident state machine revisions, baseline freeze, and explanations."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from skyguard.config import load_configs
from skyguard.detectors.seasonal import SeasonalResidualDetector
from skyguard.explain.explainer import explain, format_explanation_text
from skyguard.fusion.incident_manager import IncidentManager, StepSignal
from skyguard.types import CHANNELS, Channel, History, Reading


def _make_signals(
    t: datetime,
    target_ch: Channel,
    anomaly_score: float,
    lstm_full: float,
    companion_z: float,
    rule_reason: str = "RULE_RATIO",
    rule_score: float = 0.2,
    dev_native: float = 0.0,
    dev_z: float = 0.0,
) -> dict[Channel, StepSignal]:
    out: dict[Channel, StepSignal] = {}
    for ch in CHANNELS:
        is_target = ch == target_ch
        out[ch] = StepSignal(
            t=t,
            channel=ch,
            measured=10.0 + (dev_native if is_target else 0.0),
            anomaly_score=anomaly_score if is_target else 0.1,
            forecast_low=8.0,
            forecast_high=12.0,
            forecast_mid=10.0,
            seasonal_z=dev_z if is_target else 0.2,
            lstm_full=lstm_full if is_target else 0.0,
            lstm_withheld=lstm_full if is_target else 0.0,
            rule_score=rule_score if is_target else 0.1,
            rule_reason=rule_reason if is_target else "RULE_RATIO",
            deviation_native=dev_native if is_target else 0.0,
            deviation_z=dev_z if is_target else 0.2,
            companion_max_z=companion_z if is_target else 0.1,
            companion_shrinkage=0.0,
        )
    return out


def test_incident_revisions() -> None:
    default_cfg, _ = load_configs()
    tz = timezone(timedelta(hours=1))
    t0 = datetime(2014, 5, 1, 0, 0, tzinfo=tz)
    mgr = IncidentManager(threshold=0.95, default_cfg=default_cfg)

    # 1. Rapid weather spike accompanied by companions -> opens provisional, then reclassifies
    for step_i in range(4):
        sigs = _make_signals(
            t0 + timedelta(minutes=10 * step_i),
            "temperature",
            anomaly_score=0.98 if step_i < 2 else 0.5,
            lstm_full=0.8,
            companion_z=1.5,
            rule_reason="STEP_LIMIT" if step_i == 0 else "RULE_RATIO",
            rule_score=1.2 if step_i == 0 else 0.4,
            dev_native=-4.0 if step_i < 2 else -0.5,
            dev_z=5.0 if step_i < 2 else 0.8,
        )
        mgr.step(sigs)

    # Clear for refractory period
    for step_i in range(4, 12):
        mgr.step(
            _make_signals(
                t0 + timedelta(minutes=10 * step_i),
                "temperature",
                anomaly_score=0.1,
                lstm_full=0.0,
                companion_z=0.1,
            )
        )

    assert len(mgr.history) == 1
    inc1 = mgr.history[0]
    states = [r.to_state for r in inc1.revisions]
    assert states[0] == "OPEN_PROVISIONAL"
    assert "RECLASSIFIED_WEATHER" in states
    assert states[-1] == "CLOSED"

    # 2. Persistent isolated fault with quiet companions -> confirms fault
    t1 = t0 + timedelta(hours=4)
    for step_i in range(15):
        mgr.step(
            _make_signals(
                t1 + timedelta(minutes=10 * step_i),
                "pressure",
                anomaly_score=0.99,
                lstm_full=4.0,
                companion_z=0.2,
                rule_reason="PERSISTENCE" if step_i >= 2 else "RULE_RATIO",
                rule_score=1.1 if step_i >= 2 else 0.5,
                dev_native=-8.0,
                dev_z=8.0,
            )
        )
    assert len(mgr.history) == 2
    inc2 = mgr.history[1]
    assert inc2.state == "CONFIRMED_FAULT"
    assert [r.to_state for r in inc2.revisions[:2]] == ["OPEN_PROVISIONAL", "CONFIRMED_FAULT"]


def test_baseline_freeze() -> None:
    default_cfg, _ = load_configs()
    tz = timezone(timedelta(hours=1))
    t0 = datetime(2014, 6, 1, 0, 0, tzinfo=tz)
    table = {ch: np.full((366, 24), 10.0) for ch in CHANNELS}
    ar = {ch: np.array([0.0, 0.0, 0.0]) for ch in CHANNELS}
    base = {ch: 0.5 for ch in CHANNELS}
    res = {ch: 0.01 for ch in CHANNELS}
    seasonal = SeasonalResidualDetector(table, ar, base, res, 3, 0.05, 0.02, 2.5, 10.0, 3)

    mgr = IncidentManager(
        threshold=0.95,
        default_cfg=default_cfg,
        on_freeze_change=seasonal.set_frozen,
        freeze_enabled=True,
    )
    r0 = Reading(t=t0, values={"temperature": 10.0, "pressure": 10.0, "humidity": 10.0})
    seasonal.update(r0, History([r0], 0))
    offset_initial = seasonal.online_offset["temperature"]

    # Trigger open incident on temperature -> freezes baseline
    mgr.step(_make_signals(t0, "temperature", anomaly_score=0.99, lstm_full=3.0, companion_z=0.1, dev_z=6.0))
    assert seasonal.frozen["temperature"] is True

    r_fault = Reading(
        t=t0 + timedelta(minutes=10),
        values={"temperature": 40.0, "pressure": 10.0, "humidity": 10.0},
    )
    seasonal.update(r_fault, History([r0, r_fault], 1))
    assert seasonal.online_offset["temperature"] == offset_initial


def test_explain() -> None:
    default_cfg, _ = load_configs()
    tz = timezone(timedelta(hours=1))
    t0 = datetime(2014, 7, 1, 0, 0, tzinfo=tz)
    mgr = IncidentManager(threshold=0.95, default_cfg=default_cfg)
    mgr.step(
        _make_signals(
            t0,
            "pressure",
            anomaly_score=0.995,
            lstm_full=5.2,
            companion_z=0.15,
            rule_reason="GAP",
            rule_score=1.5,
            dev_native=-12.0,
            dev_z=12.0,
        )
    )
    inc = mgr.history[0]
    expl = explain(inc)
    for key in (
        "measured",
        "forecast_band",
        "deviation_native",
        "duration_reports",
        "anomaly_score",
        "fault_confidence",
        "severity",
        "companion_summary",
        "revisions",
    ):
        assert key in expl
    txt = format_explanation_text(expl)
    assert "anomaly_score=" in txt
    assert "fault_confidence=" in txt
    assert "severity=" in txt
