"""Evaluation plots. matplotlib is imported lazily (optional 'plots' extra)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("matplotlib is required for plots (install the 'plots' extra).") from exc
    return plt


def _save(fig, plt, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]], labels: Sequence[str], output_path: str | Path, title: str = ""
) -> Path:
    """Rows = actual class, columns = predicted class."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center")
    return _save(fig, plt, output_path)


def plot_class_distribution(
    distributions: Mapping[str, Mapping[str, Mapping[str, float]]], output_path: str | Path
) -> Path:
    """Plot class counts by partition using evaluate.class_distribution output."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5, 4))
    parts = list(distributions)
    classes = list(next(iter(distributions.values())))
    width = 0.8 / len(classes)
    for k, c in enumerate(classes):
        ax.bar(
            [i + k * width for i in range(len(parts))],
            [distributions[p][c]["count"] for p in parts],
            width,
            label=c,
        )
    ax.set_xticks([i + width * (len(classes) - 1) / 2 for i in range(len(parts))], parts)
    ax.set_ylabel("Rows")
    ax.legend()
    return _save(fig, plt, output_path)
