"""Tests for DWD cross-station event analysis."""
from __future__ import annotations

import pandas as pd

from scripts.analyze_dwd_priority_events import analyze_event


def test_cross_station_event_metrics_use_exact_timestamp_alignment() -> None:
    rows = []
    for timestamp, values in [
        ("2024-08-13 18:50:00", [(20.0, 80.0, True), (22.0, 70.0, False), (18.0, 90.0, False)]),
        ("2024-08-13 19:00:00", [(21.0, 81.0, True), (23.0, 71.0, True), (19.0, 91.0, False)]),
    ]:
        for station_id, (temperature, humidity, anomaly) in zip(
            ["00044", "00073", "00091"], values, strict=True
        ):
            rows.append({
                "timestamp": pd.Timestamp(timestamp),
                "station_id": station_id,
                "station_name": station_id,
                "temperature_c": temperature,
                "humidity_pct": humidity,
                "anomaly_score": 0.2,
                "is_anomaly_candidate": anomaly,
                "model_split": "test",
            })
    frame = pd.DataFrame(rows)
    detail, summary = analyze_event(frame, {
        "event_id": "EVENT_TEST",
        "anchor": "2024-08-13 18:50:00",
        "start": "2024-08-13 18:50:00",
        "end": "2024-08-13 19:00:00",
    })
    assert len(detail) == 6
    assert summary["timestamps_with_all_stations"] == 2
    assert summary["timestamps_with_2plus_anomalous_stations"] == 1
    assert summary["maximum_simultaneous_anomalous_stations"] == 2
    assert summary["median_cross_station_temperature_range_c"] == 4.0
