#!/usr/bin/env python3
"""Download and validate the three DWD 10-minute pilot ZIP archives.

Uses retry and HTTP Range resume when supported. Partial transfers are retained
as .part files so rerunning the command can resume instead of starting over.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany/"
    "climate/10_minutes/air_temperature/historical/"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = PROJECT_ROOT / "data" / "raw" / "dwd" / "archives"
REPORT_DIR = PROJECT_ROOT / "reports" / "data_quality"
PILOT_STATIONS = {
    "00044": "Groessenkneten",
    "00073": "Aldersbach-Kramersepp",
    "00091": "Alsfeld-Eifa",
}
START_DATE = "20200101"
END_DATE = "20251231"
TIMEOUT_SECONDS = 240
MAX_ATTEMPTS = 5
CHUNK_SIZE = 256 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def zip_is_valid(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def download_archive(station_id: str) -> Path:
    filename = f"10minutenwerte_TU_{station_id}_{START_DATE}_{END_DATE}_hist.zip"
    url = BASE_URL + filename
    destination = ARCHIVE_DIR / filename
    partial = ARCHIVE_DIR / (filename + ".part")

    print(f"\nDownloading station {station_id}: {PILOT_STATIONS[station_id]}")
    print(url)
    if destination.exists():
        if zip_is_valid(destination):
            print(f"Existing archive is valid; skipping ({destination.stat().st_size:,} bytes).")
            return destination
        print("Existing archive failed ZIP validation; preserving it and using .redownload.")
        destination = ARCHIVE_DIR / (filename + ".redownload")
        partial = ARCHIVE_DIR / (filename + ".redownload.part")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "SkyGuardAI-research/1.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            print(f"Attempt {attempt}/{MAX_ATTEMPTS}: resuming at byte {offset:,}")
        else:
            print(f"Attempt {attempt}/{MAX_ATTEMPTS}: starting download")

        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                status = getattr(response, "status", response.getcode())
                append_mode = bool(offset and status == 206)
                if offset and status == 200:
                    print("Server ignored Range; restarting this attempt from byte zero.")
                mode = "ab" if append_mode else "wb"
                received = 0
                with partial.open(mode) as output:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        output.write(chunk)
                        received += len(chunk)
                print(f"Received {received:,} bytes; partial size {partial.stat().st_size:,}.")

            if not zip_is_valid(partial):
                raise RuntimeError("Downloaded file is not yet a complete valid ZIP archive.")
            partial.replace(destination)
            print(f"Saved and validated: {destination} ({destination.stat().st_size:,} bytes)")
            return destination

        except urllib.error.HTTPError as exc:
            print(f"HTTP error on attempt {attempt}: {exc}")
            if exc.code == 416 and partial.exists():
                partial.unlink()
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"Download failed after {MAX_ATTEMPTS} attempts: {exc}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            print(f"Attempt {attempt} failed: {exc}")
            if attempt == MAX_ATTEMPTS:
                suffix = f" Partial data retained at {partial}" if partial.exists() else ""
                raise RuntimeError(f"Download failed after {MAX_ATTEMPTS} attempts.{suffix}") from exc

        if attempt < MAX_ATTEMPTS:
            delay = min(10 * attempt, 40)
            print(f"Waiting {delay} seconds before retry…")
            time.sleep(delay)

    raise RuntimeError(f"Could not download station {station_id}.")


def inspect_archive(path: Path, station_id: str) -> dict[str, str | int]:
    with zipfile.ZipFile(path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP integrity failed: {bad_member}")
        members = [
            name for name in archive.namelist()
            if name.lower().endswith((".txt", ".csv")) and not name.endswith("/")
        ]
        if len(members) != 1:
            raise RuntimeError(
                f"{path.name}: expected exactly one TXT/CSV member, found {members}"
            )
        member = members[0]
        raw = archive.read(member)
        preview = None
        encoding = None
        for candidate in ("utf-8", "latin-1", "cp1252"):
            try:
                preview = raw.decode(candidate)
                encoding = candidate
                break
            except UnicodeDecodeError:
                continue
        if preview is None:
            preview = raw.decode("latin-1", errors="replace")
            encoding = "latin-1 (replacement)"
        lines = preview.splitlines()
        print(f"{station_id} | {member} | {len(lines):,} lines | {encoding}")
        for line in lines[:3]:
            print("  " + line[:300])

    return {
        "station_id": station_id,
        "station_name": PILOT_STATIONS[station_id],
        "archive": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "zip_integrity": "OK",
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    print("SKYGUARD AI — DWD PILOT ARCHIVE DOWNLOAD")
    print(f"Archive folder: {ARCHIVE_DIR}")
    print(f"Period: {START_DATE} to {END_DATE}")
    print("Stations: " + ", ".join(PILOT_STATIONS))

    try:
        for station_id in PILOT_STATIONS:
            archive_path = download_archive(station_id)
            manifest_rows.append(inspect_archive(archive_path, station_id))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Incomplete .part files are retained; rerun this command to resume.", file=sys.stderr)
        return 1

    manifest_path = REPORT_DIR / "dwd_pilot_archive_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nDownload and ZIP validation complete. Manifest: {manifest_path}")
    for row in manifest_rows:
        print(
            f"{row['station_id']} | {row['station_name']} | "
            f"{row['size_bytes']:,} bytes | SHA256 {row['sha256']}"
        )
    print("\nNext: python scripts/parse_dwd_pilot_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
