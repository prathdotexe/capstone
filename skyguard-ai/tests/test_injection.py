"""Phase 6 test: logged, seeded, non-overlapping fault injection reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd

from skyguard.config import load_configs
from skyguard.eval.injection import apply_injection_plan, generate_injection_plan


def test_injection_repro() -> None:
    default_cfg, channels_cfg = load_configs()
    tz = "Etc/GMT-1"
    n = 3500
    idx = pd.date_range("2014-01-01 00:00:00", periods=n, freq="10min", tz=tz)
    rng = np.random.default_rng(99)
    df = pd.DataFrame(
        {
            "ts": idx,
            "temperature": 8.0 + np.cumsum(rng.normal(0.0, 0.1, size=n)),
            "pressure": 1005.0 + np.cumsum(rng.normal(0.0, 0.05, size=n)),
            "humidity": np.clip(70.0 + np.cumsum(rng.normal(0.0, 0.3, size=n)), 20.0, 95.0),
            "exclude_from_fit": False,
            "flag_long_gap": False,
            "flag_missing": False,
            "flag_replay": False,
            "flag_sentinel": False,
            "flag_imputed": False,
            "segment_id": 0,
        }
    )

    p1 = generate_injection_plan(df, "validation", default_cfg, seed=42, events_per_type=3)
    p2 = generate_injection_plan(df, "validation", default_cfg, seed=42, events_per_type=3)
    assert p1 == p2
    assert p1["n_events"] == 15

    # Verify non-overlapping
    events = p1["events"]
    for a, b in zip(events[:-1], events[1:]):
        assert a["end_idx"] < b["start_idx"]

    df_faulted = apply_injection_plan(df, p1, channels_cfg)
    assert len(df_faulted) == len(df)
    # Every injected event modified or flagged its span
    for ev in events:
        s, e, ch, ft = ev["start_idx"], ev["end_idx"], ev["channel"], ev["fault_type"]
        if ft == "gap":
            assert df_faulted[ch].iloc[s : e + 1].isna().all()
        elif ft == "frozen":
            assert df_faulted[ch].iloc[s : e + 1].nunique() == 1
        elif ft == "replay":
            assert df_faulted["flag_replay"].iloc[s : e + 1].all()
        else:
            assert not np.allclose(
                df_faulted[ch].iloc[s : e + 1].to_numpy(),
                df[ch].iloc[s : e + 1].to_numpy(),
            )
