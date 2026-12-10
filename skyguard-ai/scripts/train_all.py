"""Train Rules, Seasonal Residual, Isolation Forest, and Causal LSTMs on training splits."""

from __future__ import annotations

import argparse
import json

import pandas as pd
from loguru import logger

from skyguard.config import load_configs, project_root
from skyguard.detectors.iforest import IsolationForestDetector
from skyguard.detectors.rules import RulesDetector
from skyguard.detectors.seasonal import SeasonalResidualDetector
from skyguard.types import CHANNELS, Channel


def train_classical() -> None:
    root = project_root()
    default_cfg, channels_cfg = load_configs()
    df_clean = pd.read_parquet(root / "data" / "processed" / "jena_clean.parquet")
    feats_df = pd.read_parquet(root / "data" / "processed" / "jena_features.parquet")
    with (root / "models" / "robust_scales.json").open("r", encoding="utf-8") as f:
        robust_scales = json.load(f)

    rules = RulesDetector.fit(df_clean, default_cfg, channels_cfg)
    rules.save(root / "models" / "rules_thresholds.json")
    logger.info("Saved Rules thresholds")

    seasonal = SeasonalResidualDetector.fit(df_clean, default_cfg, channels_cfg)
    seasonal.save(root / "models" / "seasonal_model.json")
    logger.info("Saved Seasonal Residual model")

    iforest_full = IsolationForestDetector.fit(
        df_clean, feats_df, robust_scales, default_cfg, channels_cfg, include_cross_channel=True
    )
    iforest_full.save(root / "models" / "iforest_full.pkl")
    logger.info("Saved Isolation Forest (full)")

    iforest_nocross = IsolationForestDetector.fit(
        df_clean, feats_df, robust_scales, default_cfg, channels_cfg, include_cross_channel=False
    )
    iforest_nocross.save(root / "models" / "iforest_nocross.pkl")
    logger.info("Saved Isolation Forest (no cross-channel)")


def train_lstm_channel(channel: Channel) -> None:
    import torch

    from skyguard.detectors.lstm import CausalLSTMDetector

    root = project_root()
    default_cfg, channels_cfg = load_configs()
    df_clean = pd.read_parquet(root / "data" / "processed" / "jena_clean.parquet")

    net, norm_stats, resolutions = CausalLSTMDetector.fit_channel(
        df_clean, default_cfg, channels_cfg, channel
    )
    lstm_dir = root / "models" / "lstm"
    lstm_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), lstm_dir / f"lstm_{channel}.pt")

    meta = {
        "norm_stats": norm_stats,
        "resolutions": resolutions,
        "window": int(default_cfg["lstm"]["window"]),
        "quantiles": [float(q) for q in default_cfg["lstm"]["quantiles"]],
        "cadence_minutes": float(default_cfg["dataset"]["cadence_minutes"]),
        "max_interp_steps": int(default_cfg["features"]["max_interpolated_gap_steps"]),
        "hidden_dim": int(default_cfg["lstm"]["hidden"]),
    }
    with (lstm_dir / "lstm_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Saved LSTM [{}] to {}", channel, lstm_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SkyGuard AI detectors")
    parser.add_argument("--stage", choices=["all", "classical", "lstm"], default="all")
    parser.add_argument("--channel", choices=[*CHANNELS, "all"], default="all")
    args = parser.parse_args()

    if args.stage in ("all", "classical"):
        train_classical()

    if args.stage in ("all", "lstm"):
        chs: tuple[Channel, ...] = CHANNELS if args.channel == "all" else (args.channel,)  # type: ignore[assignment]
        for ch in chs:
            train_lstm_channel(ch)


if __name__ == "__main__":
    main()
