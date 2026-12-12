import json
from dataclasses import FrozenInstanceError, replace

import pytest

from cse383_pipeline import config
from cse383_pipeline.config import DecisionGateError, Decisions, default_config, require_decisions_resolved


def test_seed_is_deterministic_constant():
    assert config.SEED == 383
    assert default_config().seed == config.SEED


def test_config_is_frozen_and_serialisable():
    cfg = default_config()
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 1  # type: ignore[misc]
    d = cfg.to_dict()
    json.dumps(d)
    assert d["threshold_rule"].startswith("median")


def test_all_gates_closed_by_default():
    assert len(default_config().decisions.unresolved()) == 4


def test_gate_raises_with_hold_message():
    with pytest.raises(DecisionGateError, match="HOLD"):
        require_decisions_resolved(default_config())


def test_gate_passes_only_when_every_decision_resolved():
    partial = replace(default_config(), decisions=Decisions(classification_scope_confirmed=True))
    with pytest.raises(DecisionGateError):
        require_decisions_resolved(partial)
    require_decisions_resolved(replace(default_config(), decisions=Decisions(True, True, True, True)))


def test_task_definition_constants():
    assert config.CLASS_LABELS == ("Low", "High")
    assert config.POSITIVE_CLASS == "High"
    assert config.TARGET_COLUMN == "Y1"
    assert config.TARGET_COLUMN not in config.FEATURE_COLUMNS
    assert "Y2" in config.EXCLUDED_TARGET_COLUMNS and "Y2" not in config.FEATURE_COLUMNS
    assert len(config.FEATURE_COLUMNS) == 8


def test_tree_complexity_controls_are_set():
    assert config.TREE_MAX_DEPTH == 3 and config.TREE_MIN_SAMPLES_LEAF == 10
