"""Configuration loading and path resolution for SkyGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_configs(
    default_path: Path | None = None,
    channels_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = project_root()
    default_cfg = load_yaml(default_path or (root / "configs" / "default.yaml"))
    channels_cfg = load_yaml(channels_path or (root / "configs" / "channels.yaml"))
    return default_cfg, channels_cfg
