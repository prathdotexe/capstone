"""Generate logged, seeded fault-injection plans for validation and test splits."""

from __future__ import annotations

import pandas as pd
from loguru import logger

from skyguard.config import load_configs, project_root
from skyguard.eval.injection import generate_injection_plan, save_injection_plan


def main() -> None:
    root = project_root()
    default_cfg, _ = load_configs()
    df_clean = pd.read_parquet(root / "data" / "processed" / "jena_clean.parquet")
    seed = int(default_cfg["injection"]["seed"])

    for split_name in ("validation", "test"):
        df_split = df_clean[df_clean["split"] == split_name].reset_index(drop=True)
        plan = generate_injection_plan(df_split, split_name, default_cfg, seed=seed)
        out_path = root / "data" / "injections" / f"{split_name}_{seed}.json"
        save_injection_plan(plan, out_path)
        logger.info(
            "Saved {} injection plan: {} events, {} controls -> {}",
            split_name,
            plan["n_events"],
            plan["n_controls"],
            out_path,
        )


if __name__ == "__main__":
    main()
