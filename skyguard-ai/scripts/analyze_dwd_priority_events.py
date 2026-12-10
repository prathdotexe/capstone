#!/usr/bin/env python3
"""Create timestamp-aligned, descriptive cross-station summaries for reviewed DWD windows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data/processed/dwd/dwd_pilot_anomaly_results.parquet"
DEFAULT_EVENTS = ROOT / "skyguard-ai/configs/dwd_priority_events.yaml"
DEFAULT_OUTPUT = ROOT / "reports/modeling/dwd/priority_event_validation/pattern_analysis"
STATION_ORDER = ["00044", "00073", "00091"]


def analyze_event(data: pd.DataFrame, event: dict) -> tuple[pd.DataFrame, dict]:
    start, end = pd.Timestamp(event["start"]), pd.Timestamp(event["end"])
    anchor = pd.Timestamp(event["anchor"])
    subset = data.loc[data["timestamp"].between(start, end)].copy()
    subset = subset.loc[subset["model_split"] == "test"].copy()
    subset["station_id"] = subset["station_id"].astype(str).str.zfill(5)

    if subset.empty:
        raise ValueError(f"{event['event_id']}: no test observations found in configured window")

    # Use exact timestamps only. Do not interpolate or forward-fill between stations.
    grouped = subset.groupby("timestamp", sort=True)
    metrics = grouped.agg(
        stations_observed_at_timestamp=("station_id", "nunique"),
        cross_station_temperature_range_c=("temperature_c", lambda x: x.max() - x.min()),
        cross_station_humidity_range_pct=("humidity_pct", lambda x: x.max() - x.min()),
        anomalous_stations_at_timestamp=("is_anomaly_candidate", "sum"),
        median_temperature_c=("temperature_c", "median"),
        median_humidity_pct=("humidity_pct", "median"),
    ).reset_index()
    subset = subset.merge(metrics, on="timestamp", how="left", validate="many_to_one")
    subset["temperature_deviation_from_station_median_c"] = (
        subset["temperature_c"] - subset["median_temperature_c"]
    )
    subset["humidity_deviation_from_station_median_pct"] = (
        subset["humidity_pct"] - subset["median_humidity_pct"]
    )
    subset["event_id"] = event["event_id"]
    subset = subset.rename(columns={"anomaly_score": "anomaly_score"})
    subset = subset[[
        "event_id", "timestamp", "station_id", "station_name", "temperature_c",
        "humidity_pct", "anomaly_score", "is_anomaly_candidate",
        "stations_observed_at_timestamp", "cross_station_temperature_range_c",
        "cross_station_humidity_range_pct",
        "temperature_deviation_from_station_median_c",
        "humidity_deviation_from_station_median_pct",
        "anomalous_stations_at_timestamp",
    ]].rename(columns={"is_anomaly_candidate": "is_anomaly"})

    station_rates = []
    for station_id in STATION_ORDER:
        station_rows = subset.loc[subset["station_id"] == station_id]
        if not station_rows.empty:
            count = int(station_rows["is_anomaly"].sum())
            total = len(station_rows)
            station_rates.append(
                f"{station_id}: {count}/{total} ({count / total * 100:.1f}%)"
            )

    complete_timestamps = metrics.loc[metrics["stations_observed_at_timestamp"] == len(STATION_ORDER)]
    summary = {
        "event_id": event["event_id"],
        "event_timestamp": anchor,
        "window_start": start,
        "window_end": end,
        "observations": int(len(subset)),
        "stations_represented": int(subset["station_id"].nunique()),
        "timestamps_with_all_stations": int(len(complete_timestamps)),
        "timestamps_with_2plus_anomalous_stations": int(
            (metrics["anomalous_stations_at_timestamp"] >= 2).sum()
        ),
        "timestamps_with_all_stations_anomalous": int(
            (
                metrics["anomalous_stations_at_timestamp"]
                == metrics["stations_observed_at_timestamp"]
            ).sum()
        ),
        "maximum_simultaneous_anomalous_stations": int(
            metrics["anomalous_stations_at_timestamp"].max()
        ),
        "median_cross_station_temperature_range_c": float(
            complete_timestamps["cross_station_temperature_range_c"].median()
        ) if not complete_timestamps.empty else np.nan,
        "maximum_cross_station_temperature_range_c": float(
            complete_timestamps["cross_station_temperature_range_c"].max()
        ) if not complete_timestamps.empty else np.nan,
        "median_cross_station_humidity_range_pct": float(
            complete_timestamps["cross_station_humidity_range_pct"].median()
        ) if not complete_timestamps.empty else np.nan,
        "maximum_cross_station_humidity_range_pct": float(
            complete_timestamps["cross_station_humidity_range_pct"].max()
        ) if not complete_timestamps.empty else np.nan,
        "station_anomaly_rates": " | ".join(station_rates),
        "interpretation": "Descriptive model agreement and station disagreement; not fault confirmation.",
    }
    return subset, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input not found: {args.input}")
    if not args.events.is_file():
        parser.error(f"event config not found: {args.events}")

    data = pd.read_parquet(args.input)
    required = {
        "station_id", "timestamp", "station_name", "temperature_c", "humidity_pct",
        "anomaly_score", "is_anomaly_candidate", "model_split",
    }
    missing = required - set(data.columns)
    if missing:
        parser.error(f"input is missing required columns: {sorted(missing)}")
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    config = yaml.safe_load(args.events.read_text(encoding="utf-8"))
    detail_frames, summaries = [], []
    for event in config.get("events", []):
        detail, summary = analyze_event(data, event)
        detail_frames.append(detail)
        summaries.append(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    details = pd.concat(detail_frames, ignore_index=True)
    summary = pd.DataFrame(summaries)
    details.to_csv(args.output_dir / "timestamp_level_cross_station_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "event_pattern_summary.csv", index=False)

    lines = [
        "# SkyGuard AI — DWD Priority Event Pattern Analysis",
        "",
        "## Scope",
        "",
        f"- Observation rows analyzed: {len(details):,}",
        f"- Priority review windows: {len(summary)}",
        "- Analysis: exact-timestamp cross-station comparison and descriptive anomaly synchronization.",
        "- Windows are selected review intervals, not labelled faults or confirmed weather events.",
        "",
        "## Event summaries",
        "",
    ]
    for row in summaries:
        lines.extend([
            f"### {row['event_id']} — {row['event_timestamp']}",
            "",
            f"- Observations: {row['observations']}",
            f"- Stations represented: {row['stations_represented']}",
            f"- Timestamps with at least two anomalous stations: {row['timestamps_with_2plus_anomalous_stations']}",
            f"- Timestamps with all represented stations anomalous: {row['timestamps_with_all_stations_anomalous']}",
            f"- Maximum simultaneously anomalous stations: {row['maximum_simultaneous_anomalous_stations']}",
            f"- Median cross-station temperature range: {row['median_cross_station_temperature_range_c']:.2f} °C",
            f"- Maximum cross-station temperature range: {row['maximum_cross_station_temperature_range_c']:.2f} °C",
            f"- Median cross-station humidity range: {row['median_cross_station_humidity_range_pct']:.2f} percentage points",
            f"- Maximum cross-station humidity range: {row['maximum_cross_station_humidity_range_pct']:.2f} percentage points",
            f"- Station anomaly rates: {row['station_anomaly_rates']}",
            "",
        ])
    lines.extend([
        "## Interpretation guardrails",
        "",
        "- A high anomaly rate means the model flagged unusual observations in the selected window; it is not a fault probability.",
        "- Cross-station ranges describe disagreement at aligned timestamps; they do not identify which station is incorrect.",
        "- Simultaneous anomaly counts describe model agreement, not independent confirmation of a physical event.",
        "- Investigate station metadata, sensor siting, maintenance logs, and trusted nearby references before assigning a cause.",
    ])
    (args.output_dir / "event_pattern_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
