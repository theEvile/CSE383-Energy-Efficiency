"""Training and final evaluation orchestration.

Order is fixed: decision gates -> dataset present -> SHA-256 verified -> schema
validated -> one seeded split -> threshold = median of TRAINING Y1 -> labels for train
and test using that one threshold -> fit on training rows only.

There is no tuning and no model selection: both models have fixed, documented
parameters. The test set is used only by ``run_final_evaluation``, once, and both
models are scored on exactly the same test rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import DecisionGateError, ProjectConfig, default_config, require_decisions_resolved
from .evaluate import class_distribution, classification_metrics
from .ingest import DatasetNotFoundError, load_dataset, require_dataset_file, resolve_dataset_path
from .models import MODEL_NAMES, get_model, model_parameters
from .preprocess import LeakageError, TargetDiscretiser
from .provenance import ProvenanceError, load_metadata, verify_file
from .split import geometry_group_train_test_indices
from .validate import DataValidationError, raise_if_invalid, validate_dataframe


class FinalTestGateError(RuntimeError):
    """Raised when the test set is requested before the configuration is frozen."""


def _assert_split_disjoint(train_idx: list[int], test_idx: list[int]) -> None:
    """Independent guard: no row index may appear in both partitions."""
    overlap = set(train_idx) & set(test_idx)
    if overlap:
        raise LeakageError(f"Train and test indices overlap ({len(overlap)} rows).")


def _prepare(cfg: ProjectConfig, dataset_path: str | Path | None) -> dict[str, Any]:
    require_decisions_resolved(cfg)
    path = resolve_dataset_path(cfg, dataset_path)
    require_dataset_file(path)
    sha = verify_file(path, metadata=load_metadata(cfg.metadata_path))
    df = load_dataset(cfg, path)
    raise_if_invalid(validate_dataframe(df, cfg))
    train_idx, test_idx, test_geometry_keys = geometry_group_train_test_indices(
        df,
        geometry_columns=("X1", "X2", "X3", "X4", "X5"),
        test_size=cfg.test_size,
        seed=cfg.seed,
    )
    _assert_split_disjoint(train_idx, test_idx)
    X = df[list(cfg.feature_columns)].astype(float).values.tolist()
    y = df[cfg.target_column].astype(float).tolist()
    disc = TargetDiscretiser().fit_on_split(y, train_idx, test_idx)  # training targets only
    labels = disc.transform(y)  # one fixed threshold for every row
    _geom_cols = ["X1", "X2", "X3", "X4", "X5"]
    _geom = df[_geom_cols].astype(float).values.tolist()
    _keys = [tuple(row) for row in _geom]
    train_geometry_keys = sorted({_keys[i] for i in train_idx})
    test_geometry_set = {tuple(float(v) for v in k) for k in test_geometry_keys}
    train_geometry_set = set(train_geometry_keys)
    geometry_overlap = len(train_geometry_set & test_geometry_set)
    return {
        "X": [[*r] for r in X], "labels": labels, "threshold": disc.threshold,
        "train_idx": train_idx, "test_idx": test_idx,
        "test_geometry_keys": test_geometry_keys,
        "train_geometry_keys": train_geometry_keys,
        "geometry_overlap": geometry_overlap,
        "sha256": sha,
    }


def _fit(name: str, cfg: ProjectConfig, data: dict[str, Any]):
    tr = data["train_idx"]
    model = get_model(name, cfg)
    model.fit([data["X"][i] for i in tr], [data["labels"][i] for i in tr])
    return model


def _predict(model, data: dict[str, Any], idx: list[int]) -> tuple[list[str], list[str]]:
    truth = [data["labels"][i] for i in idx]
    return truth, [str(p) for p in model.predict([data["X"][i] for i in idx])]


def run_training(
    config: ProjectConfig | None = None,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit both models on the training partition. Reports training-side facts only."""
    cfg = config or default_config()
    data = _prepare(cfg, dataset_path)
    _assert_split_disjoint(data["train_idx"], data["test_idx"])
    train_labels = [data["labels"][i] for i in data["train_idx"]]
    models: dict[str, Any] = {}
    for name in MODEL_NAMES:
        truth, pred = _predict(_fit(name, cfg, data), data, data["train_idx"])
        models[name] = {"train_metrics": classification_metrics(truth, pred)}
    from .manifest import build_run_manifest, build_split_record

    split_record = build_split_record(data, cfg)
    manifest = build_run_manifest(cfg, split_data=data)
    return {
        "seed": cfg.seed,
        "dataset_sha256": data["sha256"],
        "threshold_y1": data["threshold"],
        "threshold_source": "median of training-partition Y1",
        "n_train": len(data["train_idx"]),
        "n_test": len(data["test_idx"]),
        "class_distribution_train": class_distribution(train_labels),
        "model_parameters": model_parameters(),
        "models": models,
        "split": split_record,
        "manifest": manifest,
        "test_set_evaluated": False,
    }


def run_final_evaluation(
    config: ProjectConfig | None = None,
    dataset_path: str | Path | None = None,
    *,
    config_frozen: bool = False,
) -> dict[str, Any]:
    """Score both models once on the same held-out test rows. Do not use for tuning."""
    if not config_frozen:
        raise FinalTestGateError(
            "Final evaluation requires config_frozen=True: threshold rule, model "
            "parameters and split must be fixed before the test set is touched."
        )
    cfg = config or default_config()
    data = _prepare(cfg, dataset_path)
    test_idx = data["test_idx"]
    if set(data["train_idx"]) & set(test_idx):
        raise LeakageError("Train and test indices overlap.")
    results: dict[str, Any] = {}
    for name in MODEL_NAMES:
        truth, pred = _predict(_fit(name, cfg, data), data, test_idx)
        results[name] = classification_metrics(truth, pred)
    test_labels = [data["labels"][i] for i in test_idx]
    return {
        "seed": cfg.seed,
        "dataset_sha256": data["sha256"],
        "threshold_y1": data["threshold"],
        "n_train": len(data["train_idx"]),
        "n_test": len(test_idx),
        "class_distribution_train": class_distribution([data["labels"][i] for i in data["train_idx"]]),
        "class_distribution_test": class_distribution(test_labels),
        "model_parameters": model_parameters(),
        "models": results,
        "test_set_evaluated": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CSE383 classification pipeline entry point.")
    parser.add_argument(
        "--final-evaluation",
        action="store_true",
        help="Score both models on the test set (once).",
    )
    parser.add_argument("--confirm-frozen", action="store_true", help="Assert the configuration is frozen.")
    args = parser.parse_args(argv)
    try:
        if args.final_evaluation:
            result = run_final_evaluation(config_frozen=args.confirm_frozen)
        else:
            result = run_training()
    except (
        DecisionGateError,
        DatasetNotFoundError,
        ProvenanceError,
        DataValidationError,
        FinalTestGateError,
        LeakageError,
    ) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
