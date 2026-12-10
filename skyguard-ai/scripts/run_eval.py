"""Run validation calibration and frozen test evaluation, saving reports/results.json."""

from __future__ import annotations

import argparse
import json

from loguru import logger

from skyguard.config import load_configs, project_root
from skyguard.eval.runner import (
    run_calibration_stage,
    run_full_evaluation,
    run_test_ablations_stage,
    run_test_final_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SkyGuard AI calibration & evaluation.")
    parser.add_argument(
        "--stage",
        choices=["all", "calibrate", "ablations", "final"],
        default="all",
        help="Execution stage so each step stays well under timeout.",
    )
    args = parser.parse_args()

    root = project_root()
    default_cfg, channels_cfg = load_configs()

    if args.stage == "calibrate":
        run_calibration_stage(root, default_cfg, channels_cfg)
        return
    if args.stage == "ablations":
        run_test_ablations_stage(root, default_cfg, channels_cfg)
        return
    if args.stage == "final":
        results = run_test_final_stage(root, default_cfg, channels_cfg)
    else:
        results = run_full_evaluation(root, default_cfg, channels_cfg)

    out_path = root / "reports" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved evaluation results to {}", out_path)


if __name__ == "__main__":
    main()
