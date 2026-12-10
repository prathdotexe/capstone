#!/usr/bin/env python3
"""Train chronological per-station Isolation Forest baselines for the DWD pilot.

Scores are unsupervised anomaly candidates, not fault probabilities or labels.
Imputation and scaling are fitted on the training segment only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
STATIONS = ["00044", "00073", "00091"]
CONTAMINATION = 0.01
TEST_FRACTION = 0.30
RANDOM_STATE = 42
N_ESTIMATORS = 100


def add_causal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build per-station trailing features; no centered or future-looking windows."""
    out = frame.sort_values("timestamp").copy().set_index("timestamp")
    minutes_since_previous = (
        out.index.to_series().diff().dt.total_seconds().div(60.0)
    )
    out["flag_time_gap"] = minutes_since_previous.notna() & minutes_since_previous.ne(10.0)
    for channel in ("temperature", "humidity"):
        source = "humidity_pct" if channel == "humidity" else "temperature_c"
        out[f"{channel}_change_10m"] = out[source].diff().where(
            minutes_since_previous.eq(10.0)
        )
        out[f"{channel}_rolling_mean_1h"] = out[source].rolling("1h", min_periods=3).mean()
        out[f"{channel}_rolling_std_1h"] = out[source].rolling("1h", min_periods=3).std()
        out[f"{channel}_rolling_mean_6h"] = out[source].rolling("6h", min_periods=6).mean()

    hour = out.index.hour + out.index.minute / 60.0
    day = out.index.dayofyear
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["day_of_year_sin"] = np.sin(2 * np.pi * day / 365.25)
    out["day_of_year_cos"] = np.cos(2 * np.pi * day / 365.25)
    return out.reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/dwd/dwd_pilot_observations.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/dwd")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/dwd_baseline")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/modeling/dwd")
    parser.add_argument("--contamination", type=float, default=CONTAMINATION)
    parser.add_argument("--test-fraction", type=float, default=TEST_FRACTION)
    args = parser.parse_args()

    if not 0.0 < args.contamination < 0.5:
        parser.error("--contamination must be between 0 and 0.5")
    if not 0.1 <= args.test_fraction <= 0.5:
        parser.error("--test-fraction must be between 0.1 and 0.5")
    if not args.input.is_file():
        print(f"ERROR: input dataset not found: {args.input}", file=sys.stderr)
        print("Run scripts/parse_dwd_pilot_data.py first.", file=sys.stderr)
        return 1

    data = pd.read_parquet(args.input)
    required = {"station_id", "timestamp", "temperature_c", "humidity_pct"}
    missing = required - set(data.columns)
    if missing:
        print(f"ERROR: missing columns: {sorted(missing)}", file=sys.stderr)
        return 1

    data["station_id"] = data["station_id"].astype(str).str.zfill(5)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).copy()
    feature_columns = [
        "temperature_c", "humidity_pct", "dew_point_c",
        "temperature_change_10m", "humidity_change_10m",
        "temperature_rolling_mean_1h", "temperature_rolling_std_1h",
        "humidity_rolling_mean_1h", "humidity_rolling_std_1h",
        "temperature_rolling_mean_6h", "humidity_rolling_mean_6h",
        "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    scored_frames, summaries = [], []

    for station_id in STATIONS:
        station = data.loc[data["station_id"] == station_id].copy()
        station = station.sort_values("timestamp").drop_duplicates("timestamp", keep="first")
        station = add_causal_features(station)
        station = station.dropna(subset=["temperature_c", "humidity_pct"]).reset_index(drop=True)
        if len(station) < 1000:
            print(f"WARNING: station {station_id} has only {len(station)} usable rows; skipped.")
            continue

        split_at = int(len(station) * (1.0 - args.test_fraction))
        train, test = station.iloc[:split_at].copy(), station.iloc[split_at:].copy()
        active_features = [c for c in feature_columns if c in station.columns]
        # Drop features entirely missing in training; never fit from test values.
        active_features = [c for c in active_features if train[c].notna().any()]
        if not active_features:
            print(f"WARNING: station {station_id} has no usable training features; skipped.")
            continue

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", IsolationForest(
                n_estimators=N_ESTIMATORS,
                contamination=args.contamination,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ])
        pipeline.fit(train[active_features])

        test_predictions = pipeline.predict(test[active_features])
        for subset, label in ((train, "train"), (test, "test")):
            part = subset.copy()
            part["anomaly_score"] = -pipeline.decision_function(part[active_features])
            part["model_prediction"] = pipeline.predict(part[active_features])
            part["is_anomaly_candidate"] = part["model_prediction"].eq(-1)
            part["model_split"] = label
            part["model_name"] = "isolation_forest"
            scored_frames.append(part)

        model_path = args.model_dir / f"isolation_forest_{station_id}.joblib"
        joblib.dump({
            "pipeline": pipeline,
            "feature_columns": active_features,
            "station_id": station_id,
            "train_end_timestamp": str(train["timestamp"].max()),
            "test_start_timestamp": str(test["timestamp"].min()),
            "contamination_setting": args.contamination,
            "interpretation": "Unsupervised anomaly candidate score; not fault probability.",
        }, model_path)

        summaries.append({
            "station_id": station_id,
            "station_name": str(station["station_name"].iloc[0]) if "station_name" in station else station_id,
            "usable_rows": len(station),
            "training_rows": len(train),
            "testing_rows": len(test),
            "train_end_timestamp": str(train["timestamp"].max()),
            "test_start_timestamp": str(test["timestamp"].min()),
            "test_end_timestamp": str(test["timestamp"].max()),
            "test_anomaly_candidates": int(np.sum(test_predictions == -1)),
            "test_anomaly_candidate_pct": round(
                float(np.mean(test_predictions == -1) * 100), 4
            ),
            "features_used": ",".join(active_features),
            "model_file": str(model_path.relative_to(ROOT)),
            "interpretation": "Candidate unusual observations; not verified sensor faults.",
        })

    if len(scored_frames) != len(STATIONS) * 2:
        print("ERROR: one or more station models were not produced; inspect warnings.", file=sys.stderr)
        return 1

    results = pd.concat(scored_frames, ignore_index=True).sort_values(
        ["station_id", "timestamp"]
    )
    result_path = args.output_dir / "dwd_pilot_anomaly_results.parquet"
    summary = pd.DataFrame(summaries)
    results.to_parquet(result_path, index=False)
    summary.to_csv(args.report_dir / "baseline_model_summary.csv", index=False)
    (args.report_dir / "baseline_model_summary.txt").write_text(
        "SKYGUARD AI — DWD BASELINE MODEL SUMMARY\n"
        "========================================\n\n"
        f"Model: Isolation Forest ({N_ESTIMATORS} trees)\n"
        f"Chronological split: {(1-args.test_fraction):.0%} train / {args.test_fraction:.0%} test\n"
        f"Contamination setting: {args.contamination:.3%} (model parameter, not fault prevalence)\n"
        "Features: temperature and humidity with causal trailing features; dew point if available.\n"
        "Pressure is excluded because it was entirely missing in the archived pilot data.\n"
        "No labelled faults are available; do not report accuracy, precision, recall, or F1.\n\n"
        + summary.to_string(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved scored data: {result_path}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
