"""Section 5.3 profiling of the raw Jena Climate CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def profile_raw_jena(
    raw_csv_path: Path,
    default_cfg: dict[str, Any],
    channels_cfg: dict[str, Any],
) -> dict[str, Any]:
    df = pd.read_csv(raw_csv_path)
    df["orig_row"] = range(len(df))

    ts_col = default_cfg["dataset"]["timestamp_column"]
    ts_fmt = default_cfg["dataset"]["timestamp_format"]
    df["ts"] = pd.to_datetime(df[ts_col], format=ts_fmt)

    p_col = channels_cfg["channels"]["pressure"]["column"]
    t_col = channels_cfg["channels"]["temperature"]["column"]
    rh_col = channels_cfg["channels"]["humidity"]["column"]

    raw_cols = [c for c in df.columns if c not in ("orig_row", "ts")]
    exact_dup_mask = df.duplicated(subset=raw_cols, keep="first")
    exact_dup_df = df.loc[exact_dup_mask]
    ts_dup_mask = df.duplicated(subset=["ts"], keep="first")

    arrival_diffs_min = df["ts"].diff().dt.total_seconds().div(60.0)
    out_of_order_count = int((arrival_diffs_min < 0).sum())

    df_sorted = df.loc[~exact_dup_mask].sort_values(["ts", "orig_row"]).reset_index(drop=True)
    unique_ts = df_sorted["ts"].drop_duplicates().sort_values().reset_index(drop=True)
    cadence = float(default_cfg["dataset"]["cadence_minutes"])
    ts_diffs_min = unique_ts.diff().dt.total_seconds().div(60.0)
    gaps_mask = ts_diffs_min > cadence
    gap_rows = []
    for idx in unique_ts.index[gaps_mask]:
        gap_min = float(ts_diffs_min.iloc[idx])
        gap_rows.append(
            {
                "start": unique_ts.iloc[idx - 1].strftime("%Y-%m-%d %H:%M"),
                "end": unique_ts.iloc[idx].strftime("%Y-%m-%d %H:%M"),
                "minutes": int(round(gap_min)),
                "missing_steps": int(round(gap_min / cadence)) - 1,
            }
        )

    pf_mask = (df_sorted["ts"] >= "2011-06-06 13:20:00") & (
        df_sorted["ts"] <= "2011-06-06 14:10:00"
    )
    pf_around = (df_sorted["ts"] >= "2011-06-06 12:50:00") & (
        df_sorted["ts"] <= "2011-06-06 14:40:00"
    )
    pf_side = df_sorted.loc[pf_around & ~pf_mask]

    rh_100 = df_sorted[rh_col] == 100.0
    run_id = (rh_100 != rh_100.shift()).cumsum()
    runs = (
        df_sorted.loc[rh_100]
        .groupby(run_id[rh_100])
        .agg(length=("ts", "count"), start=("ts", "min"), end=("ts", "max"))
        .sort_values("length", ascending=False)
    )
    longest_rh100 = runs.iloc[0] if len(runs) > 0 else None

    dt_step = df_sorted["ts"].diff().dt.total_seconds().div(60.0)
    t_step = df_sorted[t_col].diff()
    rapid_cool_count = int(((dt_step == cadence) & (t_step <= -3.0)).sum())

    sentinel_counts = {}
    for col in raw_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            cnt = int((df[col] == -9999).sum())
            if cnt > 0:
                sentinel_counts[col] = cnt

    dup_dates = sorted(exact_dup_df["ts"].dt.strftime("%Y-%m-%d").unique().tolist())
    fit_year = int(default_cfg["splits"]["fault_free_fit_year"])
    df_fit_year = df_sorted[df_sorted["ts"].dt.year == fit_year]
    fit_year_dt = df_fit_year["ts"].diff().dt.total_seconds().div(60.0)

    return {
        "record_count": int(len(df)),
        "span_start": df["ts"].min().strftime("%Y-%m-%d %H:%M"),
        "span_end": df["ts"].max().strftime("%Y-%m-%d %H:%M"),
        "exact_duplicate_count": int(exact_dup_mask.sum()),
        "duplicate_timestamp_count": int(ts_dup_mask.sum()),
        "exact_duplicate_dates": dup_dates,
        "out_of_order_arrival_count": out_of_order_count,
        "gaps_over_10min_count": len(gap_rows),
        "gaps": gap_rows,
        "pressure_fault_min": float(df_sorted.loc[pf_mask, p_col].min()),
        "pressure_fault_max": float(df_sorted.loc[pf_mask, p_col].max()),
        "pressure_side_min": float(pf_side[p_col].min()),
        "pressure_side_max": float(pf_side[p_col].max()),
        "pressure_fault_count": int(pf_mask.sum()),
        "pinned_rh_100_length": int(longest_rh100["length"]) if longest_rh100 is not None else 0,
        "pinned_rh_100_start": (
            longest_rh100["start"].strftime("%Y-%m-%d %H:%M") if longest_rh100 is not None else ""
        ),
        "pinned_rh_100_end": (
            longest_rh100["end"].strftime("%Y-%m-%d %H:%M") if longest_rh100 is not None else ""
        ),
        "rapid_cooling_3c_count": rapid_cool_count,
        "sentinel_counts": sentinel_counts,
        "fit_year": fit_year,
        "fit_year_rows": int(len(df_fit_year)),
        "fit_year_gaps": int((fit_year_dt > cadence).sum()),
        "fit_year_dups": int(exact_dup_df["ts"].dt.year.eq(fit_year).sum()),
        "fit_year_t_min": float(df_fit_year[t_col].min()),
        "fit_year_t_max": float(df_fit_year[t_col].max()),
        "fit_year_p_min": float(df_fit_year[p_col].min()),
        "fit_year_p_max": float(df_fit_year[p_col].max()),
    }


def print_profile(summary: dict[str, Any]) -> None:
    print("\n=== Jena Climate Profile (Spec Section 5.3 Check) ===")
    print(
        f"Records and span     : {summary['record_count']:,} records, "
        f"{summary['span_start']} to {summary['span_end']}"
    )
    print(
        f"Replayed packets     : {summary['exact_duplicate_count']} exact duplicates "
        f"(dates: {summary['exact_duplicate_dates']}), "
        f"{summary['duplicate_timestamp_count']} total duplicate timestamps, "
        f"{summary['out_of_order_arrival_count']} out-of-order steps"
    )
    print(f"Gaps over 10 minutes : {summary['gaps_over_10min_count']} gaps -> {summary['gaps']}")
    print(
        f"Real pressure fault  : 2011-06-06 13:20..14:10 ({summary['pressure_fault_count']} rows), "
        f"p={summary['pressure_fault_min']:.2f}..{summary['pressure_fault_max']:.2f} mbar "
        f"vs side {summary['pressure_side_min']:.2f}..{summary['pressure_side_max']:.2f} mbar"
    )
    print(
        f"Pinned humidity      : RH=100% for {summary['pinned_rh_100_length']} reports "
        f"from {summary['pinned_rh_100_start']} to {summary['pinned_rh_100_end']}"
    )
    print(
        f"Genuine rapid cooling: {summary['rapid_cooling_3c_count']} "
        "reports with <= -3.0 degC / 10 min"
    )
    print(f"Sentinels (-9999)    : {summary['sentinel_counts']}")
    print(
        f"Fit year ({summary['fit_year']}) check: rows={summary['fit_year_rows']}, "
        f"gaps={summary['fit_year_gaps']}, dups={summary['fit_year_dups']}, "
        f"p=[{summary['fit_year_p_min']:.2f}, {summary['fit_year_p_max']:.2f}], "
        f"T=[{summary['fit_year_t_min']:.2f}, {summary['fit_year_t_max']:.2f}]"
    )
