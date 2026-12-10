"""Dataset-configurable sentinel decoder (Spec Section 7.4 & 17)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def decode_sentinels(
    df: pd.DataFrame,
    dataset_name: str,
    channels_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, dict[str, dict[str, int]]]:
    sentinels_map = channels_cfg.get("sentinels", {})
    if dataset_name not in sentinels_map:
        raise ValueError(f"Unknown dataset '{dataset_name}' in channels.yaml sentinels")

    ds_cfg = sentinels_map[dataset_name]
    raw_codes: dict[Any, str] = ds_cfg.get("codes", {})
    code_to_label: dict[float, str] = {float(k): str(v) for k, v in raw_codes.items()}

    out = df.copy()
    target_cols = (
        [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]
        if ds_cfg.get("columns", "all") == "all"
        else list(ds_cfg["columns"])
    )
    target_cols = [c for c in target_cols if c != "orig_row"]

    flag_sentinel = pd.Series(False, index=out.index, dtype=bool)
    counts_by_col: dict[str, dict[str, int]] = {}

    for col in target_cols:
        series = out[col]
        col_counts: dict[str, int] = {}
        for code_val, label in code_to_label.items():
            mask = series == code_val
            n = int(mask.sum())
            if n > 0:
                flag_sentinel = flag_sentinel | mask
                col_counts[label] = col_counts.get(label, 0) + n
                out.loc[mask, col] = np.nan
        if col_counts:
            counts_by_col[col] = col_counts

    return out, flag_sentinel, counts_by_col
