"""Schema and data-quality validation. Reports problems; never silently repairs data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import EXPECTED_ROW_COUNT, ProjectConfig, default_config


class DataValidationError(ValueError):
    """Raised when the dataset fails validation."""


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_columns(columns: Iterable[str], config: ProjectConfig | None = None) -> ValidationReport:
    cfg = config or default_config()
    cols = list(columns)
    report = ValidationReport()
    required = list(cfg.feature_columns) + [cfg.target_column]
    missing = [c for c in required if c not in cols]
    if missing:
        report.errors.append(f"Missing required columns: {missing}")
    extra = [c for c in cols if c not in required]
    if extra:
        report.warnings.append(f"Unexpected extra columns (kept out of features): {extra}")
    if len(set(cols)) != len(cols):
        report.errors.append("Duplicate column names present.")
    return report


def validate_dataframe(df: Any, config: ProjectConfig | None = None) -> ValidationReport:
    """Check schema, missing values, numeric types, row count, and duplicate rows."""
    import pandas as pd

    cfg = config or default_config()
    report = validate_columns(list(df.columns), cfg)
    if not report.ok:
        return report
    used = list(cfg.feature_columns) + [cfg.target_column]
    for col in used:
        if not pd.api.types.is_numeric_dtype(df[col]):
            report.errors.append(f"Column {col} is not numeric (dtype={df[col].dtype}).")
        n_null = int(df[col].isna().sum())
        if n_null:
            report.errors.append(f"Column {col} has {n_null} missing values.")
    if len(df) != EXPECTED_ROW_COUNT:
        report.warnings.append(
            f"Row count {len(df)} differs from documented {EXPECTED_ROW_COUNT} (unverified claim)."
        )
    n_dup = int(df.duplicated(subset=used).sum())
    if n_dup:
        report.warnings.append(f"{n_dup} duplicated rows on used columns; inspect before deciding.")
    return report


def raise_if_invalid(report: ValidationReport) -> None:
    if not report.ok:
        raise DataValidationError("; ".join(report.errors))
