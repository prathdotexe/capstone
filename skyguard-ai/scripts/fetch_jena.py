"""Download and verify Jena Climate 2009-2016 dataset with raw MANIFEST.json."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from skyguard.config import load_configs, project_root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = project_root()
    default_cfg, _ = load_configs()
    url = default_cfg["dataset"]["url"]
    raw_filename = default_cfg["dataset"]["raw_filename"]

    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / f"{raw_filename}.zip"
    csv_path = raw_dir / raw_filename

    if not csv_path.exists():
        logger.info("Downloading Jena Climate dataset from {}", url)
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        logger.info("Extracted CSV to {}", csv_path)
    else:
        logger.info("Using existing raw CSV at {}", csv_path)

    manifest = {
        "dataset": default_cfg["dataset"]["name"],
        "source_url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_filename": csv_path.name,
        "csv_bytes": int(csv_path.stat().st_size),
        "csv_sha256": sha256_file(csv_path),
    }
    if zip_path.exists():
        manifest["zip_bytes"] = int(zip_path.stat().st_size)
        manifest["zip_sha256"] = sha256_file(zip_path)

    manifest_path = raw_dir / "MANIFEST.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote {}", manifest_path)


if __name__ == "__main__":
    main()
