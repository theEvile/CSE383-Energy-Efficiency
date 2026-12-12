"""Central project configuration: seed, paths, schema, and decision gates.

Every unresolved project decision is an explicit gate. Training code calls
``require_decisions_resolved`` and fails loudly until the owner/instructor
confirmations recorded in PROJECT_DECISIONS.md are entered in ``Decisions``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEED: int = 383
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Candidate dataset schema (UCI Energy Efficiency / ENB2012). UNVERIFIED until the
# real file has been inspected; validate.py checks these against the data.
FEATURE_COLUMNS: tuple[str, ...] = tuple(f"X{i}" for i in range(1, 9))
TARGET_COLUMN: str = "Y1"  # heating load: SOURCE of the class label, not the label itself
# Y2 (cooling load) is a second response. It is not used as a feature (it is an
# outcome of the same simulation) and is not the label. It stays in the raw file.
EXCLUDED_TARGET_COLUMNS: tuple[str, ...] = ("Y2",)

# Binary classification: Low / High, split at the TRAINING-partition median of Y1.
# Low: Y1 <= threshold. High: Y1 > threshold. High is the positive class.
CLASS_LABELS: tuple[str, str] = ("Low", "High")
POSITIVE_CLASS: str = "High"

# Decision-tree complexity controls. Fixed a priori (not tuned on the test set).
# A shallow tree with a minimum leaf size limits overfitting and stays readable.
TREE_MAX_DEPTH: int = 3
TREE_MIN_SAMPLES_LEAF: int = 10
EXPECTED_ROW_COUNT: int = 768  # per UCI documentation; UNVERIFIED
DATASET_FILENAME: str = "ENB2012_data.xlsx"  # expected name; UNVERIFIED

HOLD_TEXT = "HOLD - OWNER/INSTRUCTOR CONFIRMATION REQUIRED"


class DecisionGateError(RuntimeError):
    """Raised when work requires a project decision that is still unresolved."""


@dataclass(frozen=True)
class Decisions:
    """Mirror of PROJECT_DECISIONS.md. All gates default to unresolved (closed)."""

    # D1: instructor confirmed binary classification (median-split Y1) fits Track S.
    classification_scope_confirmed: bool = False
    # D2: instructor confirmed DummyClassifier and DecisionTreeClassifier are in the syllabus.
    algorithms_confirmed: bool = False
    # D3: instructor confirmed whether extra LO3 unsupervised evidence is expected,
    # and the answer has been recorded.
    lo3_requirement_resolved: bool = False
    # D4: owner accepted the single random split despite the grouped-structure risk.
    split_strategy_confirmed: bool = False

    def unresolved(self) -> list[str]:
        items: list[str] = []
        if not self.classification_scope_confirmed:
            items.append("D1 binary classification accepted under Track S")
        if not self.algorithms_confirmed:
            items.append("D2 DummyClassifier/DecisionTreeClassifier covered by the syllabus")
        if not self.lo3_requirement_resolved:
            items.append("D3 additional LO3 unsupervised evidence requirement")
        if not self.split_strategy_confirmed:
            items.append("D4 single random split accepted (grouped-structure risk)")
        return items


@dataclass(frozen=True)
class ProjectConfig:
    seed: int = SEED
    test_size: float = 0.25
    cv_folds: int = 5
    project_root: Path = PROJECT_ROOT
    dataset_filename: str = DATASET_FILENAME
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    target_column: str = TARGET_COLUMN
    decisions: Decisions = field(default_factory=Decisions)

    def __post_init__(self) -> None:
        if self.target_column in self.feature_columns:
            raise ValueError(
                f"target_column {self.target_column!r} must not appear in feature_columns."
            )
        forbidden = set(EXCLUDED_TARGET_COLUMNS) & set(self.feature_columns)
        if forbidden:
            raise ValueError(
                f"Excluded target columns {sorted(forbidden)} must not appear in feature_columns."
            )

    @property
    def raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def metadata_path(self) -> Path:
        return self.project_root / "data" / "metadata" / "dataset.json"

    @property
    def dataset_path(self) -> Path:
        return self.raw_dir / self.dataset_filename

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable record of the configuration (used by manifest.py)."""
        return {
            "seed": self.seed,
            "test_size": self.test_size,
            "cv_folds": self.cv_folds,
            "dataset_filename": self.dataset_filename,
            "feature_columns": list(self.feature_columns),
            "target_column": self.target_column,
            "class_labels": list(CLASS_LABELS),
            "positive_class": POSITIVE_CLASS,
            "threshold_rule": "median of target_column over the training partition only",
            "tree_max_depth": TREE_MAX_DEPTH,
            "tree_min_samples_leaf": TREE_MIN_SAMPLES_LEAF,
            "decisions": {
                "classification_scope_confirmed": self.decisions.classification_scope_confirmed,
                "algorithms_confirmed": self.decisions.algorithms_confirmed,
                "lo3_requirement_resolved": self.decisions.lo3_requirement_resolved,
                "split_strategy_confirmed": self.decisions.split_strategy_confirmed,
            },
        }


def default_config() -> ProjectConfig:
    return ProjectConfig()


def require_decisions_resolved(config: ProjectConfig | None = None) -> None:
    """Raise DecisionGateError unless every gate in PROJECT_DECISIONS.md is closed out."""
    cfg = config or default_config()
    open_items = cfg.decisions.unresolved()
    if open_items:
        raise DecisionGateError(
            f"{HOLD_TEXT}. Unresolved decisions: "
            + "; ".join(open_items)
            + ". See PROJECT_DECISIONS.md. Update Decisions in config.py only after "
            "the confirmation has actually been received."
        )
