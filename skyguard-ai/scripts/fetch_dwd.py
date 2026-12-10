"""Optional secondary dataset helper: DWD Jena station metadata & download instructions."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from skyguard.config import project_root


def main() -> None:
    root = project_root()
    out_dir = root / "data" / "raw" / "dwd_optional"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "station": "DWD Jena (Sternwarte), Station ID 02444",
        "cdc_base_url": (
            "https://opendata.dwd.de/climate_environment/CDC/observations_germany/"
            "climate/10_minutes/"
        ),
        "products": ["air_temperature/historical", "extreme_wind/historical"],
        "sentinel": -999,
        "note": (
            "Optional out-of-distribution secondary test source per Spec Section 5. "
            "Core deliverables evaluate on Jena Climate 2009-2016."
        ),
    }
    meta_path = out_dir / "README_DWD.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Wrote optional DWD metadata to {}", meta_path)


if __name__ == "__main__":
    main()
