"""The two models of the project: a DummyClassifier baseline and a simple decision tree.

No other algorithm is registered. scikit-learn is imported lazily.
"""

from __future__ import annotations

from typing import Any

from .config import (
    HOLD_TEXT,
    SEED,
    TREE_MAX_DEPTH,
    TREE_MIN_SAMPLES_LEAF,
    DecisionGateError,
    ProjectConfig,
    default_config,
)

BASELINE_NAME = "dummy_classifier"
TREE_NAME = "decision_tree"
MODEL_NAMES = (BASELINE_NAME, TREE_NAME)


def model_parameters() -> dict[str, dict[str, Any]]:
    """Documented, fixed parameters of both models (also written to the run manifest)."""
    return {
        BASELINE_NAME: {"strategy": "most_frequent"},
        TREE_NAME: {
            "criterion": "gini",
            "max_depth": TREE_MAX_DEPTH,
            "min_samples_leaf": TREE_MIN_SAMPLES_LEAF,
            "random_state": SEED,
        },
    }


def get_model(name: str, config: ProjectConfig | None = None):
    cfg = config or default_config()
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")
    if name == TREE_NAME and not cfg.decisions.algorithms_confirmed:
        raise DecisionGateError(
            f"{HOLD_TEXT}. DecisionTreeClassifier is not yet confirmed as covered by the "
            "syllabus (decision D2 in PROJECT_DECISIONS.md)."
        )
    try:
        from sklearn.dummy import DummyClassifier
        from sklearn.tree import DecisionTreeClassifier
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("scikit-learn is required for the models (installed in Phase 2).") from exc
    params = model_parameters()[name]
    if name == BASELINE_NAME:
        return DummyClassifier(**params)
    return DecisionTreeClassifier(**params)
