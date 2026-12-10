"""Tests for DWD archive parsing and causal pilot features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.parse_dwd_pilot_data import build_quality_report, parse_dwd_member
from scripts.train_dwd_baseline import add_causal_features


def test_parse_dwd_member_preserves_station_id_and_decodes_sentinel() -> None:
    raw = (
        "STATIONS_ID;MESS_DATUM;QN;PP_10;TT_10;TM5_10;RF_10;TD_10;eor\n"
        "00044;202001010000;3;-999;2.5;2.1;80.0;1.1;eor\n"
        "00044;202001010010;3;-999;2.6;2.2;81.0;1.2;eor\n"
    ).encode("latin-1")
    frame = parse_dwd_member(raw, "00044", "sample.txt")
    assert frame["station_id"].tolist() == ["00044", "00044"]
    assert frame["timestamp"].iloc[0] == pd.Timestamp("2020-01-01 00:00")
    assert frame["pressure_hpa"].isna().all()
    assert frame["temperature_c"].tolist() == [2.5, 2.6]
    assert frame["eor_valid"].all()


def test_quality_report_counts_pressure_missing_and_duplicates() -> None:
    raw = (
        "STATIONS_ID;MESS_DATUM;QN;PP_10;TT_10;TM5_10;RF_10;TD_10;eor\n"
        "00044;202001010000;3;-999;2.5;2.1;80.0;1.1;eor\n"
        "00044;202001010000;3;-999;2.6;2.2;81.0;1.2;eor\n"
    ).encode()
    frame = parse_dwd_member(raw, "00044", "sample.txt")
    report = build_quality_report(frame).iloc[0]
    assert report["pressure_hpa_missing_pct"] == 100.0
    assert report["duplicate_timestamps"] == 1
    assert report["invalid_timestamps"] == 0


def test_dwd_features_are_causal() -> None:
    times = pd.date_range("2024-01-01", periods=20, freq="10min")
    frame = pd.DataFrame({
        "timestamp": times,
        "temperature_c": np.arange(20, dtype=float),
        "humidity_pct": np.linspace(50, 70, 20),
    })
    base = add_causal_features(frame)
    changed = frame.copy()
    changed.loc[15:, "temperature_c"] = 9999.0
    altered = add_causal_features(changed)
    pd.testing.assert_frame_equal(base.iloc[:15], altered.iloc[:15])


def test_step_change_is_masked_after_a_timestamp_gap() -> None:
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 00:10", "2024-01-01 00:40",
        ]),
        "temperature_c": [10.0, 11.0, 30.0],
        "humidity_pct": [50.0, 51.0, 80.0],
    })
    features = add_causal_features(frame)
    assert features["temperature_change_10m"].iloc[1] == 1.0
    assert pd.isna(features["temperature_change_10m"].iloc[2])
    assert bool(features["flag_time_gap"].iloc[2])
