"""Dataset identity: metadata loading and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .config import default_config

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceError(RuntimeError):
    """Raised when dataset identity cannot be established."""


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metadata(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else default_config().metadata_path
    if not p.is_file():
        raise ProvenanceError(f"Dataset metadata not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def pinned_sha256(metadata: dict[str, Any]) -> str | None:
    value = metadata.get("file", {}).get("sha256")
    if value is None:
        return None
    value = str(value).strip().lower()
    if not _SHA256_RE.match(value):
        raise ProvenanceError("Pinned sha256 in dataset.json is not a 64-character hex digest.")
    return value


def verify_file(
    path: str | Path,
    metadata: dict[str, Any] | None = None,
    expected: str | None = None,
) -> str:
    """Return the file's SHA-256 if it matches the pinned hash; raise otherwise."""
    p = Path(path)
    if not p.is_file():
        raise ProvenanceError(f"Cannot verify missing file: {p}")
    pinned = expected.strip().lower() if expected else pinned_sha256(metadata or load_metadata())
    if not pinned:
        raise ProvenanceError(
            "No pinned SHA-256 for the dataset. Compute it from the owner-verified "
            "download (sha256_file) and record it in data/metadata/dataset.json first."
        )
    actual = sha256_file(p)
    if actual != pinned:
        raise ProvenanceError(f"SHA-256 mismatch for {p.name}: expected {pinned}, got {actual}.")
    return actual
