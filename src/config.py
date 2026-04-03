"""
Configuration loader.

Reads config.yaml (or a custom path) and merges with built-in defaults so
callers always get a fully-populated dict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "name": "qwen3.5:9b",
        "timeout": 120,
        "max_retries": 3,
        # How long Ollama keeps the model loaded in VRAM after each request (API default is 5m).
        "keep_alive": "10m",
        # Context window size (Ollama default is often 4096 for many models).
        "num_ctx": 8192,
    },
    "extraction": {
        "image_extensions": [".jpg", ".jpeg", ".png", ".heic", ".webp"],
        "confidence_threshold": "low",
        # Longest side in pixels before encoding for Ollama; 0 = send full resolution.
        # 2048 balances payload size with legible body text on typical phone photos.
        "max_long_edge_pixels": 2048,
    },
    "deduplication": {
        "enabled": True,
        "similarity_threshold": 90,
    },
    "output": {
        "default_format": "json",
        "output_dir": "output/",
    },
    "database": {
        "path": "output/highlights.db",
    },
    "watch": {
        "poll_interval": 5,
    },
    "book": {
        "title": "",
        "author": "",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """
    Load configuration from *path*, falling back to built-in defaults for
    any missing keys.
    """
    config_path = Path(path)
    if config_path.exists():
        with config_path.open() as fh:
            user_cfg = yaml.safe_load(fh) or {}
    else:
        user_cfg = {}

    return _deep_merge(_DEFAULT_CONFIG, user_cfg)
