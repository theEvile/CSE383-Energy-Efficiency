"""Report helpers. They format real results only; they never invent numbers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

EVIDENCE_COLUMNS = (
    "claim_id",
    "claim",
    "evidence_type",
    "source_artifact",
    "command_or_script",
    "seed",
    "dataset_sha256",
    "status",
    "verified_by",
    "notes",
)


def _dist_line(name: str, dist: dict[str, Any]) -> str:
    return f"- {name}: " + ", ".join(f"{c} {v['count']} ({v['proportion']:.1%})" for c, v in dist.items())


def render_results_section(results: dict[str, Any] | None) -> str:
    """Markdown results from train.run_final_evaluation (test set must have been evaluated)."""
    if not results or not results.get("models") or not results.get("test_set_evaluated"):
        raise ValueError("No final-evaluation results supplied; refusing to write results without evidence.")
    lines = [
        f"Threshold (median training Y1): {results['threshold_y1']:.4f}. Seed: {results['seed']}. "
        f"Dataset SHA-256: {results['dataset_sha256']}.",
        f"Rows: train {results['n_train']}, test {results['n_test']}. Positive class: High.",
        "",
        "Class distribution:",
        _dist_line("train", results["class_distribution_train"]),
        _dist_line("test", results["class_distribution_test"]),
        "",
        "| Model | Accuracy | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for name, m in results["models"].items():
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} |"
        )
    for name, m in results["models"].items():
        (ll, lh), (a, b), (c, d) = m["labels"], m["confusion_matrix"][0], m["confusion_matrix"][1]
        lines += [
            "",
            f"Confusion matrix, {name} (rows = actual, columns = predicted):",
            "",
            f"| | pred {ll} | pred {lh} |",
            "|---|---|---|",
            f"| actual {ll} | {a} | {b} |",
            f"| actual {lh} | {c} | {d} |",
        ]
    lines.append("\nSingle split, single test estimate: no variability estimate is available.")
    return "\n".join(lines) + "\n"


def write_results_section(results: dict[str, Any] | None, output_path: str | Path) -> Path:
    text = render_results_section(results)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def check_evidence_matrix(path: str | Path) -> list[str]:
    """Return problems found in the evidence matrix (empty list = consistent)."""
    problems: list[str] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != EVIDENCE_COLUMNS:
            return [f"Unexpected header: {reader.fieldnames}"]
        for row in reader:
            if row["status"] == "VERIFIED" and not (row["source_artifact"] and row["verified_by"]):
                problems.append(f"{row['claim_id']}: VERIFIED without source_artifact/verified_by")
    return problems
