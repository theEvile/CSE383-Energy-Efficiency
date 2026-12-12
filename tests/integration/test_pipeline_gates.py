"""Pipeline-level behaviour with no real dataset and no network."""

import hashlib
import json
import statistics

import pytest

from cse383_pipeline.config import DecisionGateError, Decisions, ProjectConfig, default_config
from cse383_pipeline.ingest import DatasetNotFoundError
from cse383_pipeline.split import geometry_group_train_test_indices
from cse383_pipeline.train import FinalTestGateError, main, run_final_evaluation, run_training

CONFIRMED = Decisions(True, True, True, True)  # test-only; real decisions live in config.py


def test_training_blocked_while_decisions_unresolved():
    with pytest.raises(DecisionGateError, match="HOLD"):
        run_training(default_config())


def test_cli_exits_nonzero_with_hold_message(capsys):
    assert main([]) == 2
    assert "HOLD" in capsys.readouterr().err


def test_missing_dataset_is_reported_after_gates_pass(tmp_path):
    with pytest.raises(DatasetNotFoundError):
        run_training(ProjectConfig(project_root=tmp_path, decisions=CONFIRMED))


def test_final_evaluation_requires_frozen_config():
    with pytest.raises(FinalTestGateError):
        run_final_evaluation()


def _synthetic_project(tmp_path, pd):
    raw, meta = tmp_path / "data" / "raw", tmp_path / "data" / "metadata"
    raw.mkdir(parents=True)
    meta.mkdir(parents=True)
    n = 200
    df = pd.DataFrame({f"X{j}": [float((i * (j + 3)) % 17) for i in range(n)] for j in range(1, 9)})
    df["Y1"] = [2.0 * df["X1"][i] + 0.1 * (i % 5) for i in range(n)]
    df["Y2"] = df["Y1"] * 1.1
    csv = raw / "synthetic.csv"
    df.to_csv(csv, index=False)
    (meta / "dataset.json").write_text(
        json.dumps({"file": {"sha256": hashlib.sha256(csv.read_bytes()).hexdigest()}}), encoding="utf-8"
    )
    cfg = ProjectConfig(project_root=tmp_path, dataset_filename="synthetic.csv", decisions=CONFIRMED)
    return cfg, df, csv


def test_end_to_end_on_synthetic_data(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    cfg, df, csv = _synthetic_project(tmp_path, pd)

    train = run_training(cfg)
    assert train["test_set_evaluated"] is False
    assert "class_distribution_test" not in train  # test labels untouched at this stage
    tr_idx, _, _ = geometry_group_train_test_indices(
        df,
        geometry_columns=("X1", "X2", "X3", "X4", "X5"),
        test_size=cfg.test_size,
        seed=cfg.seed,
    )
    expected = statistics.median(df["Y1"].iloc[tr_idx])
    assert train["threshold_y1"] == pytest.approx(expected)  # training-only median

    final = run_final_evaluation(cfg, config_frozen=True)
    assert final == run_final_evaluation(cfg, config_frozen=True)  # deterministic
    assert final["threshold_y1"] == train["threshold_y1"]
    assert final["n_train"] + final["n_test"] == len(df)
    assert set(final["models"]) == {"dummy_classifier", "decision_tree"}
    n_test = final["n_test"]
    for m in final["models"].values():  # both scored on identical test rows
        assert sum(map(sum, m["confusion_matrix"])) == n_test
    assert sum(v["count"] for v in final["class_distribution_test"].values()) == n_test
    # label is a clean threshold on X1, so a depth-3 tree should not lose to the baseline
    assert final["models"]["decision_tree"]["accuracy"] >= final["models"]["dummy_classifier"]["accuracy"]

    csv.write_bytes(csv.read_bytes() + b"\n")  # tamper -> provenance failure
    from cse383_pipeline.provenance import ProvenanceError

    with pytest.raises(ProvenanceError, match="mismatch"):
        run_training(cfg)


def test_run_training_rejects_overlapping_indices(monkeypatch, tmp_path):
    """MEDIUM-1: run_training must independently reject overlapping splits."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    cfg, df, _csv = _synthetic_project(tmp_path, pd)

    from cse383_pipeline import train as train_mod

    real_prepare = train_mod._prepare

    def leaky_prepare(cfg_, dataset_path_):
        data = real_prepare(cfg_, dataset_path_)
        # Inject overlap: make the first test row also a training row.
        data["train_idx"] = data["train_idx"] + [data["test_idx"][0]]
        return data

    monkeypatch.setattr(train_mod, "_prepare", leaky_prepare)

    with pytest.raises(train_mod.LeakageError):
        train_mod.run_training(cfg)
