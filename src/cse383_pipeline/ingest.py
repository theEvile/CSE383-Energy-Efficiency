"""Dataset loading. Never downloads anything; the owner places the file manually."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import ProjectConfig, default_config

SUPPORTED_SUFFIXES = (".xlsx", ".xls", ".csv")


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the dataset file is not present at the expected location."""


def resolve_dataset_path(config: ProjectConfig | None = None, path: str | Path | None = None) -> Path:
    cfg = config or default_config()
    return Path(path) if path is not None else cfg.dataset_path


def require_dataset_file(path: Path) -> None:
    if not path.is_file():
        raise DatasetNotFoundError(
            f"Dataset file not found: {path}. This project does not download data. "
            "Obtain the UCI Energy Efficiency dataset (id 242, DOI 10.24432/C51307) "
            "manually, place it in data/raw/, then pin its SHA-256 in "
            "data/metadata/dataset.json (see REPRODUCIBILITY.md)."
        )


def load_dataset(config: ProjectConfig | None = None, path: str | Path | None = None) -> Any:
    """Load the raw dataset into a pandas DataFrame (no cleaning, no row dropping)."""
    p = resolve_dataset_path(config, path)
    require_dataset_file(p)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Supported: {SUPPORTED_SUFFIXES}")
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("pandas is required to load the dataset (installed in Phase 2).") from exc
    if suffix == ".csv":
        return pd.read_csv(p)
    return pd.read_excel(p)  # requires openpyxl for .xlsx
