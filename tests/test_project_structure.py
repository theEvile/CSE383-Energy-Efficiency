"""Structure test: every planned file exists and is non-empty (except .gitkeep)."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "README.md", "PROJECT_DECISIONS.md", "REPRODUCIBILITY.md", "AI_USAGE.md",
    "CONTRIBUTION_LOG.md", "pyproject.toml", ".gitignore",
    ".github/workflows/ci.yml",
    "data/metadata/dataset.json",
    *[f"src/cse383_pipeline/{m}.py" for m in (
        "__init__", "config", "ingest", "validate", "provenance", "split",
        "preprocess", "models", "train", "evaluate", "visualize", "report", "manifest")],
    "scripts/run.ps1", "scripts/verify.ps1", "scripts/run.sh",
    "tests/test_project_structure.py",
    "reports/technical_report.md", "reports/evidence_matrix.csv",
    "docs/methodology.md", "docs/data_dictionary.md",
    "docs/validation_protocol.md", "docs/phase_plan.md",
]
GITKEEP_DIRS = ["data/raw", "data/processed", "reports", "artifacts"]


@pytest.mark.parametrize("rel", REQUIRED_FILES)
def test_required_file_nonempty(rel):
    path = ROOT / rel
    assert path.is_file(), f"missing {rel}"
    assert path.stat().st_size > 0, f"empty {rel}"


@pytest.mark.parametrize("rel", GITKEEP_DIRS)
def test_gitkeep_present(rel):
    assert (ROOT / rel / ".gitkeep").is_file()


@pytest.mark.parametrize("rel", ["tests/unit", "tests/integration"])
def test_test_dirs_have_tests(rel):
    assert list((ROOT / rel).glob("test_*.py"))


def test_no_dataset_committed():
    result = subprocess.run(
        ["git", "ls-files", "--", "data/raw"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    tracked = set(result.stdout.splitlines())
    assert tracked <= {"data/raw/.gitkeep"}, (
        f"Raw dataset files must remain untracked; found: {sorted(tracked)}"
    )
