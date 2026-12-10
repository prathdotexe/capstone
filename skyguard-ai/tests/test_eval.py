"""Phase 9 tests: budget threshold calibration and no-point-adjustment event evaluation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from skyguard.eval.metrics import calibrate_threshold, event_metrics
from skyguard.types import Incident, Revision


def test_budget() -> None:
    rng = np.random.default_rng(123)
    # 60,000 steps = 10,000 station-hours at 10-min cadence
    scores = rng.uniform(0.0, 0.98, size=(60000, 3))
    # Inject 8 distinct spikes above 0.99
    for idx in (1000, 5000, 12000, 18000, 25000, 33000, 44000, 55000):
        scores[idx : idx + 3, 0] = 0.995

    res_low = calibrate_threshold(scores, target_per_1000h=0.5, cadence_minutes=10.0, refractory_reports=6)
    res_high = calibrate_threshold(scores, target_per_1000h=1.0, cadence_minutes=10.0, refractory_reports=6)
    assert res_low["val_rate_per_1000h"] <= 0.5 + 1e-9
    assert res_high["val_rate_per_1000h"] <= 1.0 + 1e-9
    assert res_low["threshold"] >= res_high["threshold"]


def test_no_point_adjust() -> None:
    tz = timezone(timedelta(hours=1))
    t0 = datetime(2016, 1, 1, 0, 0, tzinfo=tz)
    ts_to_idx = {(t0 + timedelta(minutes=10 * i)).isoformat(): i for i in range(100)}

    # Two events: event 1 lasts [10..29], alert opens late at step 22 -> delay=12, NO backwards fill
    # Event 2 lasts [50..60], alert opens at step 80 (outside window) -> NOT detected
    events = [
        {
            "event_id": "e1",
            "fault_type": "drift",
            "channel": "pressure",
            "start_idx": 10,
            "end_idx": 29,
        },
        {
            "event_id": "e2",
            "fault_type": "spike",
            "channel": "temperature",
            "start_idx": 50,
            "end_idx": 52,
        },
    ]
    inc1 = Incident(
        id="INC-1",
        channel="pressure",
        kind="drift",
        opened_at=t0 + timedelta(minutes=220),
        state="CONFIRMED_FAULT",
        anomaly_score=0.99,
        fault_confidence=0.9,
        severity="High",
        measured=980.0,
        forecast_low=995.0,
        forecast_high=1005.0,
        deviation_native=-20.0,
        duration_reports=5,
        revisions=[
            Revision(
                t=t0 + timedelta(minutes=220),
                from_state=None,
                to_state="OPEN_PROVISIONAL",
                reason_code="TRIGGER",
            ),
            Revision(
                t=t0 + timedelta(minutes=260),
                from_state="OPEN_PROVISIONAL",
                to_state="CONFIRMED_FAULT",
                reason_code="CONFIRMED",
            ),
        ],
    )
    inc2 = Incident(
        id="INC-2",
        channel="temperature",
        kind="spike",
        opened_at=t0 + timedelta(minutes=800),  # idx 80 -> outside [50..58]
        state="CONFIRMED_FAULT",
        anomaly_score=0.99,
        fault_confidence=0.8,
        severity="Low",
        measured=25.0,
        forecast_low=10.0,
        forecast_high=15.0,
        deviation_native=10.0,
        duration_reports=1,
        revisions=[],
    )

    m = event_metrics(
        events=events,
        controls=[],
        incidents=[inc1, inc2],
        ts_to_idx=ts_to_idx,
        detection_window_reports=6,
        cadence_minutes=10.0,
        total_station_hours=16.67,
    )
    assert m["n_detected"] == 1
    assert m["event_recall"] == 0.5
    assert m["median_delay_reports"] == 12.0
    assert m["localisation_accuracy"] == 1.0
