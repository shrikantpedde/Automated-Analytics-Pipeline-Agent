"""Configuration module for DataPilot AI pipeline."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_pipeline_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load pipeline configuration from YAML file.

    Args:
        config_path: Path to YAML config file. If None, uses default pipeline.yaml.

    Returns:
        Configuration dictionary with merged settings.
    """
    if config_path is None:
        config_path = Path(__file__).parent / "pipeline.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        # Return defaults if config file doesn't exist
        return _default_config()

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config or _default_config()


def load_environment_config(env: str | None = None) -> dict[str, Any]:
    """Load environment-specific overrides.

    Args:
        env: Environment name (development, staging, production). If None,
             uses PIPELINE_ENV env var or defaults to 'development'.

    Returns:
        Environment-specific configuration overrides.
    """
    if env is None:
        env = os.environ.get("PIPELINE_ENV", "development").lower()

    env_config_path = Path(__file__).parent / "environments.yaml"
    if env_config_path.exists():
        with open(env_config_path, "r", encoding="utf-8") as f:
            configs = yaml.safe_load(f)
            return configs.get(env, configs.get("defaults", {}))
    return {}


def get_config(
    config_path: str | Path | None = None,
    env: str | None = None,
    **overrides: Any
) -> dict[str, Any]:
    """Get complete configuration with environment overrides.

    Args:
        config_path: Path to main config file
        env: Environment name
        **overrides: Additional key-value pairs to override in config

    Returns:
        Complete configuration dictionary
    """
    config = load_pipeline_config(config_path)
    env_config = load_environment_config(env)

    # Deep merge: env_config overrides config
    result = _deep_merge(config, env_config)

    # Apply additional overrides
    for key, value in overrides.items():
        if "." in key:
            parts = key.split(".")
            d = result
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value
        else:
            result[key] = value

    return result


def _default_config() -> dict[str, Any]:
    """Return default configuration."""
    return {
        "pipeline": {
            "name": "datapipeline",
            "version": "1.0.0",
            "large_file_threshold_mb": 64
        },
        "quality": {
            "null_rate_threshold": 0.5,
            "retention_threshold": 0.8
        },
        "storage": {
            "parquet_compression": "snappy"
        }
    }


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result