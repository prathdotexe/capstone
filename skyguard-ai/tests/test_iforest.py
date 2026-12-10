"""Phase 5b test: Isolation Forest fit, persistence, and scoring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from skyguard.config import load_configs
from skyguard.detectors.iforest import IsolationForestDetector
from skyguard.features.builder import compute_features_batch
from skyguard.types import History, Reading


def test_iforest_fit_and_score() -> None:
    default_cfg, channels_cfg = load_configs()
    default_cfg["iforest"]["n_estimators"] = 30
    tz = timezone(timedelta(hours=1))
    n = 300
    idx = pd.date_range("2012-03-01 00:00:00", periods=n, freq="10min", tz=tz)
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "ts": idx,
            "temperature": 10.0 + rng.normal(0.0, 0.3, size=n),
            "pressure": 1005.0 + rng.normal(0.0, 0.2, size=n),
            "humidity": 65.0 + rng.normal(0.0, 1.0, size=n),
            "split": "train",
            "exclude_from_fit": False,
            "flag_long_gap": False,
            "segment_id": 0,
            "minutes_since_prev": 10.0,
            "flag_replay": False,
            "flag_imputed": False,
        }
    )
    scales = {
        "temperature": {"step_scale": 0.3, "value_scale": 2.0},
        "pressure": {"step_scale": 0.2, "value_scale": 2.0},
        "humidity": {"step_scale": 1.0, "value_scale": 5.0},
    }
    feats = compute_features_batch(df, scales, default_cfg, channels_cfg)
    det = IsolationForestDetector.fit(df, feats, scales, default_cfg, channels_cfg)
    normal_scores = det.score_features_df(feats.iloc[160:])
    assert np.isfinite(normal_scores).all()

    r_anom = Reading(
        t=datetime(2014, 3, 1, 0, 0, tzinfo=tz),
        values={"temperature": 55.0, "pressure": 880.0, "humidity": 5.0},
    )
    outs = det.update(r_anom, History([r_anom], 0))
    assert len(outs) == 3
    assert outs[0].score > float(np.median(normal_scores))
