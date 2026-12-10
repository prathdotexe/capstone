#!/usr/bin/env python3
"""Parse the three-station DWD 10-minute pilot archives into a provenance-preserving table.

Expected input ZIP names:
10minutenwerte_TU_<station_id>_20200101_20251231_hist.zip

The archive files are deliberately not committed. Supply the local archive directory
with --archive-dir (defaults to skyguard-ai/data/raw/dwd/archives).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATIONS = {
    "00044": "Groessenkneten",
    "00073": "Aldersbach-Kramersepp",
    "00091": "Alsfeld-Eifa",
}
START_DATE = "20200101"
END_DATE = "20251231"
SOURCE_COLUMNS = {
    "STATIONS_ID": "station_id",
    "MESS_DATUM": "timestamp_raw",
    "QN": "source_qn",
    "PP_10": "pressure_hpa",
    "TT_10": "temperature_c",
    "TM5_10": "temperature_5cm_c",
    "RF_10": "humidity_pct",
    "TD_10": "dew_point_c",
    "eor": "eor",
}
VALUE_COLUMNS = [
    "pressure_hpa", "temperature_c", "temperature_5cm_c",
    "humidity_pct", "dew_point_c",
]
SENTINEL = -999.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_dwd_member(raw: bytes, expected_station: str, member_name: str) -> pd.DataFrame:
    """Parse one semicolon-delimited DWD member without losing station ID zeros."""
    decoded = None
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            decoded = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise ValueError(f"Could not decode {member_name}")

    frame = pd.read_csv(io.StringIO(decoded), sep=";", dtype=str, keep_default_na=False)
    frame.columns = [column.strip() for column in frame.columns]
    missing = set(SOURCE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{member_name}: missing DWD columns {sorted(missing)}")

    frame = frame[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)
    frame["station_id"] = frame["station_id"].astype(str).str.strip().str.zfill(5)
    unexpected = sorted(set(frame["station_id"].unique()) - {expected_station})
    if unexpected:
        raise ValueError(
            f"{member_name}: expected station {expected_station}, found {unexpected[:5]}"
        )

    frame["timestamp"] = pd.to_datetime(
        frame.pop("timestamp_raw").str.strip(), format="%Y%m%d%H%M", errors="coerce"
    )
    frame["source_qn"] = pd.to_numeric(frame["source_qn"], errors="coerce").astype("Int64")
    frame["eor_valid"] = frame.pop("eor").astype(str).str.strip().eq("eor")
    for column in VALUE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column].astype(str).str.replace(",", ".", regex=False),
                                      errors="coerce")
        frame.loc[frame[column].eq(SENTINEL), column] = np.nan
        frame[f"flag_{column}_missing"] = frame[column].isna()

    frame["station_name"] = STATIONS[expected_station]
    frame["source_member"] = member_name
    frame["source_sha256"] = sha256_bytes(raw)
    return frame


def discover_archives(archive_dir: Path) -> list[tuple[str, Path]]:
    found = []
    for station_id in STATIONS:
        name = f"10minutenwerte_TU_{station_id}_{START_DATE}_{END_DATE}_hist.zip"
        path = archive_dir / name
        if path.is_file():
            found.append((station_id, path))
    return found


def parse_archives(archive_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    archives = discover_archives(archive_dir)
    missing = sorted(set(STATIONS) - {station for station, _ in archives})
    if missing:
        raise FileNotFoundError(
            "Missing validated DWD archives for station(s): " + ", ".join(missing)
            + f". Expected them in {archive_dir}"
        )

    frames, manifest = [], []
    for station_id, archive_path in archives:
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise ValueError(f"ZIP integrity failure in {archive_path.name}: {bad_member}")
            members = [
                name for name in archive.namelist()
                if name.lower().endswith((".txt", ".csv")) and not name.endswith("/")
            ]
            if len(members) != 1:
                raise ValueError(
                    f"{archive_path.name}: expected exactly one TXT/CSV member, found {members}"
                )
            member = members[0]
            raw = archive.read(member)
            parsed = parse_dwd_member(raw, station_id, member)
            frames.append(parsed)
            manifest.append({
                "station_id": station_id,
                "station_name": STATIONS[station_id],
                "archive": archive_path.name,
                "archive_bytes": archive_path.stat().st_size,
                "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                "member": member,
                "member_sha256": sha256_bytes(raw),
                "rows": len(parsed),
                "zip_integrity": "OK",
            })

    observations = pd.concat(frames, ignore_index=True)
    observations = observations.sort_values(["station_id", "timestamp"], kind="stable")
    observations = observations.reset_index(drop=True)
    return observations, pd.DataFrame(manifest)


def build_quality_report(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for station_id, station in data.groupby("station_id", sort=True):
        timestamp = station["timestamp"]
        row = {
            "station_id": station_id,
            "station_name": STATIONS[station_id],
            "rows": int(len(station)),
            "invalid_timestamps": int(timestamp.isna().sum()),
            "invalid_eor_markers": int((~station["eor_valid"]).sum()),
            "duplicate_timestamps": int(station.duplicated(["timestamp"]).sum()),
            "first_timestamp": timestamp.min(),
            "last_timestamp": timestamp.max(),
            "source_qn_values": ",".join(
                map(str, sorted(station["source_qn"].dropna().unique().tolist()))
            ),
        }
        for column in VALUE_COLUMNS:
            row[f"{column}_missing"] = int(station[column].isna().sum())
            row[f"{column}_missing_pct"] = round(float(station[column].isna().mean() * 100), 4)
            row[f"{column}_min"] = (
                float(station[column].min()) if station[column].notna().any() else np.nan
            )
            row[f"{column}_max"] = (
                float(station[column].max()) if station[column].notna().any() else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=ROOT / "data/raw/dwd/archives")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/dwd")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/data_quality")
    args = parser.parse_args()

    try:
        data, manifest = parse_archives(args.archive_dir)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / "dwd_pilot_observations.parquet"
    manifest_path = args.report_dir / "dwd_pilot_archive_manifest.csv"
    quality_path = args.report_dir / "dwd_pilot_data_quality.csv"
    text_path = args.report_dir / "dwd_pilot_data_quality.txt"

    data.to_parquet(data_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    quality = build_quality_report(data)
    quality.to_csv(quality_path, index=False)

    with text_path.open("w", encoding="utf-8") as handle:
        handle.write("SKYGUARD AI - DWD PILOT DATA QUALITY REPORT\n")
        handle.write("=" * 76 + "\n\n")
        handle.write(f"Total observations: {len(data):,}\n")
        handle.write(f"Number of stations: {data['station_id'].nunique()}\n")
        handle.write(
            "Duplicate station/timestamp pairs: "
            f"{int(data.duplicated(['station_id', 'timestamp']).sum())}\n\n"
        )
        handle.write(quality.to_string(index=False))
        handle.write("\n\nInterpretation notes:\n")
        handle.write("- QN is a source quality flag, not a fault label.\n")
        handle.write("- DWD -999 sentinel values are represented as missing values.\n")
        handle.write("- Missing readings are not automatically faults.\n")
        handle.write("- Pressure availability must be assessed before modelling it.\n")
        handle.write("- This is a data audit, not model validation.\n")

    print(f"Parsed observations: {len(data):,}")
    print(f"Saved: {data_path}")
    print(f"Saved: {manifest_path}")
    print(f"Saved: {quality_path}")
    print(f"Saved: {text_path}")
    print(quality.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
