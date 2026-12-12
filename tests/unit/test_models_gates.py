from dataclasses import replace

import pytest

from cse383_pipeline.config import DecisionGateError, Decisions, default_config
from cse383_pipeline.models import BASELINE_NAME, MODEL_NAMES, TREE_NAME, get_model, model_parameters


def _confirmed():
    return replace(default_config(), decisions=Decisions(True, True, True, True))


def test_only_the_two_agreed_models_exist():
    assert MODEL_NAMES == ("dummy_classifier", "decision_tree")


def test_tree_blocked_until_syllabus_decision_confirmed():
    with pytest.raises(DecisionGateError, match="HOLD"):
        get_model(TREE_NAME, default_config())  # gate fires before scikit-learn is needed


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        get_model("random_forest", _confirmed())


def test_documented_complexity_controls():
    p = model_parameters()[TREE_NAME]
    assert p["max_depth"] == 3 and p["min_samples_leaf"] == 10 and p["random_state"] == 383


def test_models_are_built_with_documented_parameters():
    pytest.importorskip("sklearn")
    tree = get_model(TREE_NAME, _confirmed())
    assert tree.max_depth == 3 and tree.min_samples_leaf == 10 and tree.random_state == 383
    dummy = get_model(BASELINE_NAME, default_config())
    assert dummy.strategy == "most_frequent"


def test_dummy_predicts_training_majority_class():
    pytest.importorskip("sklearn")
    dummy = get_model(BASELINE_NAME, default_config()).fit([[0], [0], [0]], ["Low", "High", "High"])
    assert list(dummy.predict([[5], [6]])) == ["High", "High"]
