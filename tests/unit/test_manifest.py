"""Tests for run manifest construction and split recording."""

import json

from cse383_pipeline.config import default_config
from cse383_pipeline.manifest import build_run_manifest, build_split_record


def _fake_split_data(test_keys):
    return {
        "train_idx": [0, 1, 2, 3],
        "test_idx": [4, 5],
        "test_geometry_keys": test_keys,
        "train_geometry_keys": [(1.0, 1.0, 1.0, 1.0, 1.0)],
        "geometry_overlap": 0,
    }


def test_split_record_none_without_data():
    assert build_split_record(None) is None
    assert build_split_record({}) is None


def test_split_record_fields():
    keys = [(1.0, 2.0, 3.0, 4.0, 5.0), (6.0, 7.0, 8.0, 9.0, 10.0)]
    rec = build_split_record(_fake_split_data(keys))
    assert rec["strategy"] == "geometry_grouped_holdout"
    assert rec["geometry_columns"] == ["X1", "X2", "X3", "X4", "X5"]
    assert rec["seed"] == default_config().seed
    assert rec["test_fraction"] == default_config().test_size
    assert rec["n_train_rows"] == 4
    assert rec["n_test_rows"] == 2
    assert rec["n_test_geometries"] == 2
    assert rec["geometry_overlap"] == 0
    assert rec["test_geometry_keys"] == [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]]


def test_split_record_is_json_serializable():
    keys = [(1.0, 2.0, 3.0, 4.0, 5.0)]
    rec = build_split_record(_fake_split_data(keys))
    assert json.loads(json.dumps(rec)) == rec


def test_split_record_missing_keys_returns_none():
    data = {"train_idx": [0], "test_idx": [1]}
    assert build_split_record(data) is None


def test_manifest_includes_split_and_no_test_metrics():
    keys = [(1.0, 2.0, 3.0, 4.0, 5.0)]
    m = build_run_manifest(split_data=_fake_split_data(keys))
    assert "split" in m
    assert m["split"]["strategy"] == "geometry_grouped_holdout"
    assert "class_distribution_test" not in json.dumps(m)
    assert "confusion_matrix" not in json.dumps(m)


def test_manifest_without_split_data_has_no_split_key():
    m = build_run_manifest()
    assert "split" not in m


def test_manifest_deterministic_geometry_keys():
    keys = [(3.0, 1.0, 2.0, 4.0, 5.0), (1.0, 1.0, 1.0, 1.0, 1.0)]
    r1 = build_split_record(_fake_split_data(keys))["test_geometry_keys"]
    r2 = build_split_record(_fake_split_data(keys))["test_geometry_keys"]
    assert r1 == r2
    assert all(isinstance(v, float) for k in r1 for v in k)


def test_manifest_preserves_existing_fields():
    m = build_run_manifest(split_data=_fake_split_data([(1.0, 2.0, 3.0, 4.0, 5.0)]))
    for k in ("schema_version", "created_utc", "python", "platform", "packages",
              "config", "model_parameters", "unresolved_decisions"):
        assert k in m
