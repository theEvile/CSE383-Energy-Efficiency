# CSE383 Data Mining Project â€” Building Energy Efficiency Classification (PROVISIONAL)

Course project for **CSE383 Data Mining, Fall 2026**.

> **Status:** The dataset (UCI Energy Efficiency, id 242) is downloaded, validated, and pinned by SHA-256. The pipeline (geometry-grouped split, training-only path, both models, manifest and provenance) is implemented and verified by the test suite. **Final test evaluation has NOT been run**, and instructor confirmations D1-D4 remain open. See `PROJECT_DECISIONS.md`.
## Purpose

Classify simulated buildings as **Low** or **High** heating load from eight design
parameters (X1â€“X8), using the UCI Energy Efficiency dataset (ENB2012). The class label
comes from Y1 (heating load): **Low** if Y1 is at or below the median of the *training*
partition, **High** otherwise. A `DummyClassifier` is the baseline; a shallow
`DecisionTreeClassifier` is the main model.

The data are **simulated building configurations with calculated loads**, not metered
consumption from occupied buildings. Conclusions must be bounded accordingly.

## Setup overview (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock
```

`requirements-windows.lock` pins every runtime and dev dependency; it is committed and is the authoritative version set. Regenerate with:

```powershell
.\\.venv\\Scripts\\python.exe -m piptools compile --extra dev --extra plots `
    --output-file requirements-windows.lock pyproject.toml
```

Linux/WSL: create a venv (`python3.11 -m venv .venv`) and install the same lock file.

## Structure

| Path | Purpose |
|---|---|
| `src/cse383_pipeline/` | Pipeline modules (config, ingest, validate, provenance, split, preprocess, models, train, evaluate, visualize, report, manifest) |
| `data/raw`, `data/processed` | Local data (git-ignored; dataset identified by SHA-256) |
| `data/metadata/dataset.json` | Dataset provenance record |
| `tests/` | Unit, integration and structure tests (no dataset or network needed) |
| `docs/` | Methodology, data dictionary, validation protocol, phase plan |
| `reports/` | Technical report skeleton and evidence matrix |
| `artifacts/` | Run outputs (git-ignored) |
| `scripts/` | `run.ps1`, `verify.ps1`, `run.sh` helpers |
| `MANIFEST.sha256` | SHA-256 of every file created by the Phase 1 generator |

## Planned workflow

1. Obtain pending confirmations (`PROJECT_DECISIONS.md`) and record them in `config.py`.
2. Obtain the dataset manually; pin its SHA-256 in `data/metadata/dataset.json`.
3. Validate schema and data quality (no rows or features are silently dropped).
4. Make one seeded **geometry-grouped** train/test split: whole X1-X5 geometries are assigned to train or test (never split across both); leave the test set untouched.
5. Compute the median of Y1 on the training rows only; label train and test with that one threshold.
6. Fit `DummyClassifier` and `DecisionTreeClassifier` (fixed, documented parameters) on the training rows.
7. Freeze the configuration, then score both models once on the same test rows: accuracy, precision, recall, F1, confusion matrix, class distribution.
8. Write a bounded conclusion with explicit limitations; complete the evidence matrix.

## Commands (PowerShell, from the project root)

```powershell
.\scripts\verify.ps1                                   # run the test suite
.\scripts\run.ps1 test                                 # same as verify
.\scripts\run.ps1 train                                # fit on training data; blocked until decisions and data are in place
.\scripts\run.ps1 train --final-evaluation --confirm-frozen   # score on the test set (once)
```

Linux/WSL: `./scripts/run.sh test` or `./scripts/run.sh train`.

## Current state and limitations

- Decision gates D1-D4 are **still closed**: training blocks and final evaluation blocks until they are resolved and recorded.
- Training-only path implemented and verified (see `tests/`). Final test evaluation has **not** been run.
- Geometry-grouped holdout: **12 X1-X5 geometry groups to 9 train / 3 test**, seed 383, test fraction 0.25. Result: 576 train rows, 192 test rows, **0 geometry overlap**. This eliminates the cross-partition shape leakage risk the earlier row-based plan carried. D4 now asks the instructor to accept the single-split protocol.
- No lock-file regeneration or dependency security scan has been performed since the current `requirements-windows.lock` was generated.
- Dataset details in `docs/data_dictionary.md` are now verified against the downloaded file (768 rows, 10 columns, 0 missing, 0 duplicates, 12 distinct X1-X5 geometries).

## Dataset retrieval

- Source: UCI ML Repository, Energy Efficiency, dataset id **242**.
- Expected filename: `ENB2012_data.xlsx`, placed under `data/raw/`.
- Verified SHA-256 of `ENB2012_data.xlsx`: `0089fcffc1415e41e2ff63730cca5280efe54fc43d722dfde1b0aaa808e35dc4`.
- The file is **not committed** to Git (`data/raw/` is git-ignored except `.gitkeep`); identity is enforced by `data/metadata/dataset.json` and `provenance.verify_file`.
