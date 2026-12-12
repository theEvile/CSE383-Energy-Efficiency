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
GEOMETRY_COLUMNS = ("X1", "X2", "X3", "X4", "X5")


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def _geometry_key_to_list(key: Any) -> list[float]:
    """JSON-serializable, deterministic representation of one geometry key."""
    return [float(v) for v in key]


def build_split_record(
    data: dict[str, Any] | None,
    config: ProjectConfig | None = None,
) -> dict[str, Any] | None:
    """Describe the exact split used by a run. Returns None if no split data exists.

    ``data`` is the dict returned by ``train._prepare``. Test labels and metrics
    are deliberately never included here.
    """
    if not data:
        return None
    cfg = config or default_config()
    train_idx = data.get("train_idx")
    test_idx = data.get("test_idx")
    keys = data.get("test_geometry_keys")
    if train_idx is None or test_idx is None or keys is None:
        return None

    test_geometry_keys = [_geometry_key_to_list(k) for k in keys]
    train_geometries = data.get("train_geometry_keys")
    train_count = len(train_geometries) if train_geometries is not None else None

    return {
        "strategy": "geometry_grouped_holdout",
        "geometry_columns": list(GEOMETRY_COLUMNS),
        "seed": cfg.seed,
        "test_fraction": cfg.test_size,
        "n_train_rows": len(train_idx),
        "n_test_rows": len(test_idx),
        "n_train_geometries": train_count,
        "n_test_geometries": len(test_geometry_keys),
        "test_geometry_keys": test_geometry_keys,
        "geometry_overlap": data.get("geometry_overlap"),
    }


def build_run_manifest(
    config: ProjectConfig | None = None,
    extra: dict[str, Any] | None = None,
    *,
    split_data: dict[str, Any] | None = None,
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
    split_record = build_split_record(split_data, cfg)
    if split_record is not None:
        manifest["split"] = split_record
    if extra:
        manifest["extra"] = extra
    return manifest


def write_run_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
