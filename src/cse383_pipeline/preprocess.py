"""Leakage-safe target discretisation (Low/High).

The threshold is the median of the TRAINING targets only. The same fixed threshold is
then applied to training and test targets. Features are used as-is: no scaling, no
imputation and no row or feature removal, so there is nothing else to fit.
"""

from __future__ import annotations

import statistics
from typing import Sequence

from .config import CLASS_LABELS


class NotFittedError(RuntimeError):
    """Raised when transform is called before fit."""


class LeakageError(ValueError):
    """Raised when fitting would touch held-out rows."""


def assert_disjoint(fit_indices: Sequence[int], held_out_indices: Sequence[int]) -> None:
    overlap = set(fit_indices) & set(held_out_indices)
    if overlap:
        raise LeakageError(f"Fit indices overlap held-out indices ({len(overlap)} rows).")


def median_threshold(train_values: Sequence[float]) -> float:
    if not len(train_values):
        raise ValueError("Cannot compute a threshold from zero training values.")
    return float(statistics.median(train_values))


def discretise(values: Sequence[float], threshold: float) -> list[str]:
    """Low if value <= threshold, High if value > threshold."""
    low, high = CLASS_LABELS
    return [low if v <= threshold else high for v in values]


class TargetDiscretiser:
    """Fits the Low/High threshold on training targets and applies it unchanged."""

    def __init__(self) -> None:
        self.threshold: float | None = None

    def fit(self, train_values: Sequence[float]) -> "TargetDiscretiser":
        self.threshold = median_threshold(train_values)
        return self

    def fit_on_split(
        self,
        values: Sequence[float],
        train_indices: Sequence[int],
        test_indices: Sequence[int],
    ) -> "TargetDiscretiser":
        """Fit on ``values[train_indices]`` after proving they are disjoint from the test rows."""
        assert_disjoint(train_indices, test_indices)
        return self.fit([values[i] for i in train_indices])

    def transform(self, values: Sequence[float]) -> list[str]:
        if self.threshold is None:
            raise NotFittedError("Discretiser must be fitted on training targets first.")
        return discretise(values, self.threshold)
