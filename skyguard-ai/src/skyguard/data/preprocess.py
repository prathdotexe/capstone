"""8-step preprocessing pipeline for Jena Climate data (Spec Section 7)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from skyguard.data.sentinels import decode_sentinels
from skyguard.data.splits import assign_splits, compute_robust_scales, save_robust_scales


def flag_replays_and_order(df: pd.DataFrame, raw_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["flag_replay"] = out.duplicated(subset=raw_cols, keep="first")
    out["flag_ts_duplicate"] = out.duplicated(subset=["ts"], keep="first")
    running_max_ts = out["ts"].cummax()
    out["flag_out_of_order"] = out["ts"] < running_max_ts
    return out


def reindex_and_fill_short_gaps(
    df_dedup: pd.DataFrame,
    cadence_minutes: int,
    max_interp_steps: int,
    value_cols: list[str],
) -> pd.DataFrame:
    start_ts = df_dedup["ts"].min()
    end_ts = df_dedup["ts"].max()
    grid = pd.date_range(start=start_ts, end=end_ts, freq=f"{cadence_minutes}min")

    obs = df_dedup.sort_values(["ts", "orig_row"]).copy()
    obs["minutes_since_prev"] = obs["ts"].diff().dt.total_seconds().div(60.0)
    obs.loc[obs.index[0], "minutes_since_prev"] = float(cadence_minutes)
    obs = obs.set_index("ts")

    reindexed = obs.reindex(grid)
    reindexed.index.name = "ts"
    reindexed["flag_missing"] = reindexed["orig_row"].isna()

    for bcol in ("flag_replay", "flag_ts_duplicate", "flag_out_of_order", "flag_sentinel"):
        if bcol in reindexed.columns:
            reindexed[bcol] = reindexed[bcol].fillna(False).astype(bool)

    is_miss = reindexed["flag_missing"]
    run_id = (is_miss != is_miss.shift()).cumsum()
    run_lengths = is_miss.groupby(run_id).transform("sum")

    short_gap_mask = is_miss & (run_lengths <= max_interp_steps)
    long_gap_mask = is_miss & (run_lengths > max_interp_steps)

    reindexed["flag_imputed"] = short_gap_mask
    reindexed["flag_long_gap"] = long_gap_mask

    for col in value_cols:
        interp_series = reindexed[col].interpolate(method="linear", limit_area="inside")
        reindexed[col] = np.where(
            long_gap_mask,
            np.nan,
            np.where(short_gap_mask, interp_series, reindexed[col]),
        )

    reindexed.loc[short_gap_mask, "minutes_since_prev"] = float(cadence_minutes)
    reindexed.loc[long_gap_mask, "minutes_since_prev"] = np.nan

    valid_row = ~reindexed["flag_long_gap"]
    reindexed["segment_id"] = (~valid_row).cumsum()
    reindexed = reindexed.reset_index()
    return reindexed


def run_preprocessing(
    root: Path,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> Path:
    log_entries: list[dict[str, Any]] = []

    def _log(step: int, name: str, details: dict[str, Any]) -> None:
        entry = {
            "step": step,
            "name": name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **details,
        }
        log_entries.append(entry)
        logger.info("Step {} ({}): {}", step, name, details)

    raw_path = root / "data" / "raw" / default_cfg["dataset"]["raw_filename"]
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    df["orig_row"] = np.arange(len(df), dtype=np.int64)
    raw_cols = [c for c in df.columns if c != "orig_row"]
    _log(1, "load_raw", {"path": str(raw_path), "rows": int(len(df))})

    ts_col = default_cfg["dataset"]["timestamp_column"]
    ts_fmt = default_cfg["dataset"]["timestamp_format"]
    offset_hours = int(default_cfg["dataset"]["timezone_offset_hours"])
    tz_name = f"Etc/GMT-{offset_hours}" if offset_hours >= 0 else f"Etc/GMT+{abs(offset_hours)}"
    df["ts"] = pd.to_datetime(df[ts_col], format=ts_fmt).dt.tz_localize(tz_name)
    _log(
        2,
        "parse_time",
        {
            "tz": tz_name,
            "min_ts": df["ts"].min().isoformat(),
            "max_ts": df["ts"].max().isoformat(),
        },
    )

    df = flag_replays_and_order(df, raw_cols)
    flagged_replay = df.loc[df["flag_replay"] | df["flag_out_of_order"]].copy()
    _log(
        3,
        "replay_detection",
        {
            "replay_rows": int(df["flag_replay"].sum()),
            "ts_duplicate_rows": int(df["flag_ts_duplicate"].sum()),
            "out_of_order_rows": int(df["flag_out_of_order"].sum()),
        },
    )

    dataset_name = default_cfg["dataset"]["name"]
    df, flag_sentinel, sentinel_counts = decode_sentinels(df, dataset_name, channels_cfg)
    df["flag_sentinel"] = flag_sentinel
    sentinel_rows_df = df.loc[df["flag_sentinel"]].copy()
    _log(
        4,
        "decode_sentinels",
        {
            "sentinel_flagged_rows": int(flag_sentinel.sum()),
            "counts_by_column": sentinel_counts,
        },
    )

    df_dedup = df.loc[~df["flag_ts_duplicate"]].copy()
    df_dedup = df_dedup.sort_values(["ts", "orig_row"]).reset_index(drop=True)

    t_col = channels_cfg["channels"]["temperature"]["column"]
    p_col = channels_cfg["channels"]["pressure"]["column"]
    rh_col = channels_cfg["channels"]["humidity"]["column"]
    tdew_col = channels_cfg.get("optional_crosscheck_columns", {}).get("dew_point")

    rename_map = {t_col: "temperature", p_col: "pressure", rh_col: "humidity"}
    if tdew_col and tdew_col in df_dedup.columns:
        rename_map[tdew_col] = "dew_point"

    keep_cols = [
        "ts",
        "orig_row",
        *rename_map.keys(),
        "flag_replay",
        "flag_ts_duplicate",
        "flag_out_of_order",
        "flag_sentinel",
    ]
    df_study = df_dedup[keep_cols].rename(columns=rename_map)

    cadence = int(default_cfg["dataset"]["cadence_minutes"])
    max_interp = int(default_cfg["features"]["max_interpolated_gap_steps"])
    study_value_cols = ["temperature", "pressure", "humidity"] + (
        ["dew_point"] if "dew_point" in df_study.columns else []
    )
    df_grid = reindex_and_fill_short_gaps(df_study, cadence, max_interp, study_value_cols)
    _log(
        5,
        "gaps_and_grid",
        {
            "grid_rows": int(len(df_grid)),
            "missing_rows": int(df_grid["flag_missing"].sum()),
            "imputed_rows": int(df_grid["flag_imputed"].sum()),
            "unfilled_long_gap_rows": int(df_grid["flag_long_gap"].sum()),
            "segments": int(df_grid["segment_id"].nunique()),
        },
    )

    _log(6, "study_channels", {"channels": ["temperature", "pressure", "humidity"]})

    split, exclude_from_fit = assign_splits(df_grid["ts"], default_cfg)
    df_grid["split"] = split
    df_grid["exclude_from_fit"] = exclude_from_fit
    split_counts = df_grid["split"].value_counts().to_dict()
    _log(
        7,
        "splits",
        {
            "split_counts": {str(k): int(v) for k, v in split_counts.items()},
            "excluded_from_fit_rows": int(df_grid["exclude_from_fit"].sum()),
        },
    )

    parquet_path = proc_dir / "jena_clean.parquet"
    df_grid.to_parquet(parquet_path, index=False)

    def _serialize_rows(sub_df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
        records = []
        for _, r in sub_df[cols].iterrows():
            rec: dict[str, Any] = {}
            for c in cols:
                v = r[c]
                if isinstance(v, pd.Timestamp):
                    rec[c] = v.isoformat()
                elif pd.isna(v):
                    rec[c] = None
                elif isinstance(v, (np.bool_, bool)):
                    rec[c] = bool(v)
                elif isinstance(v, (np.integer, int)):
                    rec[c] = int(v)
                elif isinstance(v, (np.floating, float)):
                    rec[c] = float(v)
                else:
                    rec[c] = v
            records.append(rec)
        return records

    sidecar = {
        "removed_replays_and_out_of_order": _serialize_rows(
            flagged_replay,
            ["orig_row", "ts", t_col, p_col, rh_col, "flag_replay", "flag_out_of_order"],
        ),
        "sentinel_rows": _serialize_rows(
            sentinel_rows_df,
            ["orig_row", "ts", t_col, p_col, rh_col, "flag_sentinel"],
        ),
        "imputed_rows": _serialize_rows(
            df_grid.loc[df_grid["flag_imputed"]],
            ["ts", "temperature", "pressure", "humidity", "flag_imputed"],
        ),
        "long_gap_windows": _serialize_rows(
            df_grid.loc[df_grid["flag_long_gap"]],
            ["ts", "flag_long_gap"],
        )[:20],
        "long_gap_total_rows": int(df_grid["flag_long_gap"].sum()),
    }
    sidecar_path = proc_dir / "cleaning_sidecar.json"
    with sidecar_path.open("w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)

    robust_scales = compute_robust_scales(df_grid, default_cfg, channels_cfg)
    save_robust_scales(robust_scales, root / "models" / "robust_scales.json")

    _log(
        8,
        "save_artifacts",
        {
            "parquet": str(parquet_path),
            "sidecar": str(sidecar_path),
            "robust_scales_path": str(root / "models" / "robust_scales.json"),
        },
    )

    log_path = proc_dir / "cleaning_log.json"
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(log_entries, f, indent=2)

    return parquet_path
