import pytest

from cse383_pipeline.evaluate import class_distribution, classification_metrics, confusion_matrix
from cse383_pipeline.report import render_results_section

TRUE = ["Low", "Low", "Low", "High", "High", "High", "High", "High"]
PRED = ["Low", "Low", "High", "High", "High", "High", "Low", "Low"]


def test_confusion_matrix_layout_rows_actual_cols_predicted():
    assert confusion_matrix(TRUE, PRED) == [[2, 1], [2, 3]]


def test_metrics_with_high_as_positive_class():
    m = classification_metrics(TRUE, PRED)  # TP=3 FN=2 FP=1 TN=2
    assert m["accuracy"] == pytest.approx(5 / 8)
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 5)
    assert m["f1"] == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))


def test_all_one_class_prediction_has_zero_precision_without_error():
    m = classification_metrics(["Low", "High"], ["Low", "Low"])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["accuracy"] == 0.5


def test_class_distribution():
    d = class_distribution(TRUE)
    assert d["Low"]["count"] == 3 and d["High"]["proportion"] == pytest.approx(5 / 8)


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        classification_metrics(["Low"], ["Low", "High"])
    with pytest.raises(ValueError):
        classification_metrics(["Low"], ["Medium"])


def test_report_refuses_to_render_without_final_evaluation():
    with pytest.raises(ValueError):
        render_results_section(None)
    with pytest.raises(ValueError):
        render_results_section({"models": {"x": {}}, "test_set_evaluated": False})
