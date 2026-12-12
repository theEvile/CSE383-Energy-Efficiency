"""Deterministic geometry-grouped train/test splitting."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import pandas as pd

DEFAULT_GEOMETRY_COLUMNS: tuple[str, ...] = ("X1", "X2", "X3", "X4", "X5")


def train_test_indices(
    n: int,
    test_size: float = 0.25,
    seed: int = 383,
) -> tuple[list[int], list[int]]:
    """Legacy row-based split; kept for tests, not used by the training pipeline."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("n must be an integer.")
    if n < 2:
        raise ValueError("At least two rows are required.")
    _validate_test_size(test_size)
    _validate_seed(seed)

    indices = list(range(n))
    random.Random(seed).shuffle(indices)

    n_test = max(1, round(n * test_size))
    test_indices = sorted(indices[:n_test])
    train_indices = sorted(indices[n_test:])

    return train_indices, test_indices


def _validate_test_size(test_size: float) -> None:
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise ValueError("test_size must be a finite number.")
    if not math.isfinite(test_size):
        raise ValueError("test_size must be finite.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1.")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer (booleans are not accepted).")


def geometry_group_train_test_indices(
    dataframe: pd.DataFrame,
    geometry_columns: Sequence[str] = DEFAULT_GEOMETRY_COLUMNS,
    test_size: float = 0.25,
    seed: int = 383,
) -> tuple[list[int], list[int], list[tuple[float, ...]]]:
    """Split whole geometry groups (exact X1-X5 tuples), never individual rows."""
    _validate_test_size(test_size)
    _validate_seed(seed)

    if not geometry_columns:
        raise ValueError("At least one geometry column is required.")
    if len(set(geometry_columns)) != len(geometry_columns):
        raise ValueError("Geometry columns contain duplicates.")
    if dataframe is None or dataframe.empty:
        raise ValueError("Cannot split an empty dataframe.")

    missing = set(geometry_columns) - set(dataframe.columns)
    if missing:
        raise ValueError(f"Missing geometry columns: {sorted(missing)}")

    geometry_frame = dataframe.loc[:, list(geometry_columns)]

    if not all(pd.api.types.is_numeric_dtype(geometry_frame[c]) for c in geometry_columns):
        raise ValueError("Geometry columns must be numeric.")

    values = geometry_frame.to_numpy()
    if not pd.notna(values).all():
        raise ValueError("Geometry columns contain missing values.")
    if not all(math.isfinite(float(v)) for v in values.ravel()):
        raise ValueError("Geometry columns contain non-finite values.")

    keys = [tuple(float(v) for v in row) for row in values]
    unique_keys = sorted(set(keys))
    if len(unique_keys) < 2:
        raise ValueError("At least two distinct geometries are required.")

    n_test_groups = max(1, round(len(unique_keys) * test_size))
    n_test_groups = min(n_test_groups, len(unique_keys) - 1)

    shuffled_keys = unique_keys.copy()
    random.Random(seed).shuffle(shuffled_keys)

    test_geometry_keys = tuple(sorted(shuffled_keys[:n_test_groups]))
    test_geometry_set = set(test_geometry_keys)

    train_indices = [i for i, k in enumerate(keys) if k not in test_geometry_set]
    test_indices = [i for i, k in enumerate(keys) if k in test_geometry_set]

    train_geometries = {keys[i] for i in train_indices}
    test_geometries = {keys[i] for i in test_indices}

    if train_geometries & test_geometries:
        raise RuntimeError("Geometry leakage detected.")
    if not train_indices or not test_indices:
        raise RuntimeError("The split produced an empty partition.")

    return train_indices, test_indices, list(test_geometry_keys)
