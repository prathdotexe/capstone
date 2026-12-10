"""Profile raw Jena CSV, run 8-step preprocessing, and build causal batch features."""

from __future__ import annotations

import argparse
import json

import pandas as pd
from loguru import logger

from skyguard.config import load_configs, project_root
from skyguard.data.preprocess import run_preprocessing
from skyguard.data.profile import print_profile, profile_raw_jena
from skyguard.features.builder import compute_features_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile and build SkyGuard datasets")
    parser.add_argument("--profile", action="store_true", help="Print Section 5.3 raw data profile")
    parser.add_argument("--build", action="store_true", help="Build parquet + causal features")
    args = parser.parse_args()

    if not args.profile and not args.build:
        args.profile = True
        args.build = True

    root = project_root()
    default_cfg, channels_cfg = load_configs()
    raw_csv = root / "data" / "raw" / default_cfg["dataset"]["raw_filename"]

    if args.profile:
        summary = profile_raw_jena(raw_csv, default_cfg, channels_cfg)
        print_profile(summary)
        prof_path = root / "data" / "processed" / "raw_profile.json"
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        with prof_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if args.build:
        parquet_path = run_preprocessing(root, default_cfg, channels_cfg)
        df_clean = pd.read_parquet(parquet_path)
        with (root / "models" / "robust_scales.json").open("r", encoding="utf-8") as f:
            robust_scales = json.load(f)
        feats = compute_features_batch(df_clean, robust_scales, default_cfg, channels_cfg)
        feats_path = root / "data" / "processed" / "jena_features.parquet"
        feats.to_parquet(feats_path, index=False)
        logger.info("Saved batch features shape={} to {}", feats.shape, feats_path)


if __name__ == "__main__":
    main()
