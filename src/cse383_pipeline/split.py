"""One reproducible train/test split (standard library only).

The test indices must not influence the threshold, preprocessing, hyperparameters or
model choice. The split is a simple seeded random split; the grouped-structure risk
of this dataset is recorded as decision D4.
"""

from __future__ import annotations

import random

from .config import SEED


def train_test_indices(n: int, test_size: float = 0.2, seed: int = SEED) -> tuple[list[int], list[int]]:
    if n < 2:
        raise ValueError("Need at least 2 rows to split.")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")
    n_test = min(max(1, round(n * test_size)), n - 1)
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return sorted(order[n_test:]), sorted(order[:n_test])
