"""Phase 2 & 3 tests: sentinels, replay flags, gaps, splits, and causality/batch-stream parity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from skyguard.config import load_configs
from skyguard.data.preprocess import flag_replays_and_order, reindex_and_fill_short_gaps
from skyguard.data.sentinels import decode_sentinels
from skyguard.data.splits import assign_splits
from skyguard.features.builder import (
    FEATURE_COLUMNS,
    StreamingFeatureExtractor,
    compute_features_batch,
)
from skyguard.types import Reading


def test_sentinels() -> None:
    _, channels_cfg = load_configs()
    df = pd.DataFrame(
        {
            "T (degC)": [5.0, -9999.0],
            "p (mbar)": [990.0, 991.0],
            "rh (%)": [80.0, 81.0],
            "wv (m/s)": [1.2, -9999.0],
        }
    )
    out, flag_sentinel, counts = decode_sentinels(df, "jena", channels_cfg)
    assert bool(flag_sentinel.iloc[0]) is False
    assert bool(flag_sentinel.iloc[1]) is True
    assert np.isnan(out["T (degC)"].iloc[1])
    assert np.isnan(out["wv (m/s)"].iloc[1])
    assert counts["T (degC)"]["missing"] == 1
    assert counts["wv (m/s)"]["missing"] == 1


def test_replay_flags() -> None:
    t0 = pd.Timestamp("2012-01-01 00:10:00", tz="Etc/GMT-1")
    df = pd.DataFrame(
        {
            "ts": [
                t0,
                t0 + pd.Timedelta(minutes=10),
                t0 + pd.Timedelta(minutes=10),
                t0 + pd.Timedelta(minutes=20),
                t0 + pd.Timedelta(minutes=10),
            ],
            "T": [1.0, 2.0, 2.0, 3.0, 2.5],
        }
    )
    out = flag_replays_and_order(df, ["T"])
    assert out["flag_replay"].tolist() == [False, False, True, False, False]
    assert out["flag_ts_duplicate"].tolist() == [False, False, True, False, True]
    assert out["flag_out_of_order"].tolist() == [False, False, False, False, True]


def test_gaps() -> None:
    t0 = pd.Timestamp("2012-01-01 00:00:00", tz="Etc/GMT-1")
    # 00:00, 00:10, [gap 2 steps: 00:20, 00:30], 00:40, [gap 5 steps: 00:50..01:30], 01:40
    rows = [
        {"ts": t0, "orig_row": 0, "temperature": 10.0, "pressure": 1000.0, "humidity": 50.0},
        {
            "ts": t0 + pd.Timedelta(minutes=10),
            "orig_row": 1,
            "temperature": 11.0,
            "pressure": 1000.0,
            "humidity": 50.0,
        },
        {
            "ts": t0 + pd.Timedelta(minutes=40),
            "orig_row": 2,
            "temperature": 14.0,
            "pressure": 1000.0,
            "humidity": 50.0,
        },
        {
            "ts": t0 + pd.Timedelta(minutes=100),
            "orig_row": 3,
            "temperature": 20.0,
            "pressure": 1000.0,
            "humidity": 50.0,
        },
    ]
    df = pd.DataFrame(rows)
    out = reindex_and_fill_short_gaps(df, 10, 3, ["temperature", "pressure", "humidity"])
    # Short gap filled linearly
    assert out["flag_imputed"].iloc[2] and out["flag_imputed"].iloc[3]
    assert np.isclose(out["temperature"].iloc[2], 12.0)
    assert np.isclose(out["temperature"].iloc[3], 13.0)
    # Long gap remains NaN and splits segments
    long_rows = out[out["flag_long_gap"]]
    assert len(long_rows) == 5
    assert long_rows["temperature"].isna().all()
    assert out["segment_id"].iloc[0] != out["segment_id"].iloc[-1]


def test_splits() -> None:
    default_cfg, _ = load_configs()
    ts = pd.Series(
        [
            pd.Timestamp("2011-06-06 13:30:00", tz="Etc/GMT-1"),
            pd.Timestamp("2012-06-01 12:00:00", tz="Etc/GMT-1"),
            pd.Timestamp("2013-12-31 12:00:00", tz="Etc/GMT-1"),
            pd.Timestamp("2014-01-01 06:00:00", tz="Etc/GMT-1"),
            pd.Timestamp("2014-06-01 12:00:00", tz="Etc/GMT-1"),
            pd.Timestamp("2016-06-01 12:00:00", tz="Etc/GMT-1"),
        ]
    )
    split, exclude = assign_splits(ts, default_cfg)
    assert split.tolist() == ["train", "train", "train", "validation", "validation", "test"]
    assert exclude.tolist() == [True, False, True, True, False, False]


def test_causality() -> None:
    default_cfg, channels_cfg = load_configs()
    robust_scales = {
        "temperature": {"step_scale": 0.5, "value_scale": 5.0},
        "pressure": {"step_scale": 0.3, "value_scale": 6.0},
        "humidity": {"step_scale": 1.5, "value_scale": 10.0},
    }
    tz = timezone(timedelta(hours=1))
    t0 = datetime(2012, 3, 1, 0, 0, tzinfo=tz)
    n = 60
    rng = np.random.default_rng(7)
    base_t = 10.0 + np.cumsum(rng.normal(0.0, 0.2, size=n))
    base_p = 1005.0 + np.cumsum(rng.normal(0.0, 0.15, size=n))
    base_rh = np.clip(65.0 + np.cumsum(rng.normal(0.0, 0.8, size=n)), 10.0, 99.0)
    ts_list = [t0 + timedelta(minutes=10 * i) for i in range(n)]

    df = pd.DataFrame(
        {
            "ts": pd.Series(ts_list),
            "temperature": base_t,
            "pressure": base_p,
            "humidity": base_rh,
            "segment_id": np.zeros(n, dtype=np.int64),
            "minutes_since_prev": np.full(n, 10.0),
            "flag_replay": np.zeros(n, dtype=bool),
            "flag_imputed": np.zeros(n, dtype=bool),
        }
    )
    # Simulate an imputed gap at indices 20, 21 so row 22 has minutes_since_prev=30.0
    df.loc[[20, 21], "flag_imputed"] = True
    df.loc[22, "minutes_since_prev"] = 30.0

    batch_feats = compute_features_batch(df, robust_scales, default_cfg, channels_cfg)

    # Causality corruption test: replace rows after t_cut with extreme noise
    t_cut = 30
    df_corrupt = df.copy()
    df_corrupt.loc[t_cut + 1 :, "temperature"] = 999.0
    df_corrupt.loc[t_cut + 1 :, "pressure"] = -500.0
    corrupt_feats = compute_features_batch(df_corrupt, robust_scales, default_cfg, channels_cfg)
    pd.testing.assert_frame_equal(batch_feats.iloc[: t_cut + 1], corrupt_feats.iloc[: t_cut + 1])

    # Batch vs streaming exact parity test
    stream = StreamingFeatureExtractor(robust_scales, default_cfg, channels_cfg)
    for i in range(n):
        flags = set()
        if bool(df["flag_imputed"].iloc[i]):
            flags.add("imputed")
        r = Reading(
            t=ts_list[i],
            values={
                "temperature": float(df["temperature"].iloc[i]),
                "pressure": float(df["pressure"].iloc[i]),
                "humidity": float(df["humidity"].iloc[i]),
            },
            flags=flags,
        )
        sf = stream.update(r)
        for col in FEATURE_COLUMNS:
            bv = float(batch_feats[col].iloc[i])
            sv = float(sf[col])
            if np.isnan(bv) and np.isnan(sv):
                continue
            assert np.isclose(bv, sv, atol=1e-9, rtol=1e-9), (
                f"Mismatch at i={i}, col={col}: batch={bv} vs stream={sv}"
            )
