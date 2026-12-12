# CSE383 Data Mining Project — Building Energy Efficiency Classification (PROVISIONAL)

Course project for **CSE383 Data Mining, Fall 2026**.

> **Status: Phase 1 scaffold.** The project direction is agreed with the owner but
> **not confirmed by the instructor**. No data has been downloaded, no model has been
> trained, and there are no results. See `PROJECT_DECISIONS.md` for pending confirmations.

## Purpose

Classify simulated buildings as **Low** or **High** heating load from eight design
parameters (X1–X8), using the UCI Energy Efficiency dataset (ENB2012). The class label
comes from Y1 (heating load): **Low** if Y1 is at or below the median of the *training*
partition, **High** otherwise. A `DummyClassifier` is the baseline; a shallow
`DecisionTreeClassifier` is the main model.

The data are **simulated building configurations with calculated loads**, not metered
consumption from occupied buildings. Conclusions must be bounded accordingly.

## Setup overview

Phase 1 installs nothing. Phase 2 (separate task) creates the environment, locks
dependencies and sets up CI. Until then, tests that need `pandas` or `scikit-learn`
skip themselves if those packages are not available.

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
4. Make one seeded train/test split; leave the test set untouched.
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

## Current limitations

- Everything is blocked by closed decision gates and the missing dataset.
- One split and one test estimate: no variability estimate. Rows from the same base building shape may appear in both partitions, which can make results optimistic (decision D4).
- No lock file yet; dependency resolution is a Phase 2 task.
- Dataset details in `docs/data_dictionary.md` are unverified until the file is inspected.
