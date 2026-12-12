"""Classification metrics (standard library only). High is the positive class.

Precision, recall and F1 are 0.0 (not an error) when their denominator is zero;
the confusion matrix is always reported alongside so this stays visible.
"""

from __future__ import annotations

from typing import Sequence

from .config import CLASS_LABELS, POSITIVE_CLASS


def _check(y_true: Sequence[str], y_pred: Sequence[str]) -> None:
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    bad = (set(y_true) | set(y_pred)) - set(CLASS_LABELS)
    if bad:
        raise ValueError(f"Unexpected labels: {sorted(bad)}")


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str]) -> list[list[int]]:
    """Rows = actual, columns = predicted, order = CLASS_LABELS (Low, High)."""
    _check(y_true, y_pred)
    idx = {label: i for i, label in enumerate(CLASS_LABELS)}
    cm = [[0, 0], [0, 0]]
    for t, p in zip(y_true, y_pred, strict=True):
        cm[idx[t]][idx[p]] += 1
    return cm


def class_distribution(labels: Sequence[str]) -> dict[str, dict[str, float]]:
    n = len(labels)
    if not n:
        raise ValueError("No labels.")
    return {c: {"count": labels.count(c), "proportion": labels.count(c) / n} for c in CLASS_LABELS}


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    pos = CLASS_LABELS.index(POSITIVE_CLASS)
    neg = 1 - pos
    tp, fn = cm[pos][pos], cm[pos][neg]
    fp, tn = cm[neg][pos], cm[neg][neg]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_class": POSITIVE_CLASS,
        "labels": list(CLASS_LABELS),
        "confusion_matrix": cm,
    }
