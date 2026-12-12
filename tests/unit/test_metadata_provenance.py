import hashlib
import json
import re
from pathlib import Path

import pytest

from cse383_pipeline.provenance import ProvenanceError, load_metadata, sha256_file, verify_file

META = Path(__file__).resolve().parents[2] / "data" / "metadata" / "dataset.json"


def test_known_metadata_fields():
    k = load_metadata(META)["known_metadata"]
    assert k["uci_dataset_id"] == 242
    assert k["doi"] == "10.24432/C51307"
    assert k["paper_doi"] == "10.1016/j.enbuild.2012.03.003"
    assert k["license"] == "CC BY 4.0"
    assert re.match(r"^10\.\d{4,9}/\S+$", k["doi"])
    assert re.match(r"^10\.\d{4,9}/\S+$", k["paper_doi"])


def test_targets_and_status_are_provisional():
    m = load_metadata(META)
    assert m["task"]["candidate_target"].startswith("Y1")
    assert "classification" in m["task"]["type"]
    assert m["task"]["candidate_excluded_target"].startswith("Y2")
    assert m["file"]["downloaded"] is False and m["file"]["validated"] is False
    assert m["file"]["sha256"] is None
    assert "simulated" in m["nature_of_data"].lower()
    assert m["needs_verification"]


def test_hash_matches_hashlib(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"energy" * 1000)
    assert sha256_file(f) == hashlib.sha256(b"energy" * 1000).hexdigest()


def test_verify_accepts_match_and_rejects_mismatch(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"abc")
    good = hashlib.sha256(b"abc").hexdigest()
    assert verify_file(f, expected=good.upper()) == good
    with pytest.raises(ProvenanceError, match="mismatch"):
        verify_file(f, expected="0" * 64)


def test_verify_requires_pinned_hash(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"abc")
    with pytest.raises(ProvenanceError, match="No pinned"):
        verify_file(f, metadata=json.loads(META.read_text(encoding="utf-8")))


def test_verify_missing_file(tmp_path):
    with pytest.raises(ProvenanceError, match="missing"):
        verify_file(tmp_path / "nope.csv", expected="0" * 64)


def test_malformed_pinned_hash_rejected(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"abc")
    with pytest.raises(ProvenanceError, match="64-character"):
        verify_file(f, metadata={"file": {"sha256": "xyz"}})
