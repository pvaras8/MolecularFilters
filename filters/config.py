"""Configuration loading and validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve_model_paths(config: dict[str, Any], config_path: Path) -> None:
    for name in ("toxicity", "chemist"):
        value = config["models"][name]
        path = Path(value).expanduser()
        if not path.is_absolute():
            # Bundled defaults are repository-relative; overrides are config-relative.
            candidate = config_path.parent / path
            if not candidate.exists() and config_path != ROOT / "config.yaml":
                path = candidate
            else:
                path = ROOT / path
        config["models"][name] = path.resolve()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    default_path = ROOT / "config.yaml"
    with default_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config_path = Path(path).expanduser().resolve() if path else default_path
    if path:
        with config_path.open(encoding="utf-8") as handle:
            override = yaml.safe_load(handle) or {}
        config = _merge(config, override)
    _resolve_model_paths(config, config_path)
    if config["device"] not in {"auto", "cpu", "gpu"}:
        raise ValueError("device must be one of: auto, cpu, gpu")
    return config
