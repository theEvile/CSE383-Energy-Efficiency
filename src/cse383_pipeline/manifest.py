"""Run manifest: records what configuration and environment produced a run."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .config import ProjectConfig, default_config
from .models import model_parameters

TRACKED_PACKAGES = ("numpy", "pandas", "openpyxl", "scikit-learn", "matplotlib")


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def build_run_manifest(
    config: ProjectConfig | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config or default_config()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "config": cfg.to_dict(),
        "model_parameters": model_parameters(),
        "unresolved_decisions": cfg.decisions.unresolved(),
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_run_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
