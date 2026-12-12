# Reproducibility

Every reported number must be regenerable from recorded inputs. This file lists what
must be recorded; fields are filled in as the project progresses. Do not fill in a
value that has not actually been observed.

| Item | Where recorded | Current status |
|---|---|---|
| Random seed | `config.SEED` (383) | Set |
| Dataset identity (name, id, DOI, license) | `data/metadata/dataset.json` | Recorded (candidate) |
| Dataset file SHA-256 | `data/metadata/dataset.json` → `file.sha256` | NOT SET — dataset not downloaded |
| Dataset version / retrieval date | `data/metadata/dataset.json` | NOT SET |
| Python version | run manifest (`manifest.py`) | Recorded per run |
| Package versions | run manifest; lock file (Phase 2) | No lock file yet |
| Split logic | `split.py` (one seeded shuffle; test fraction in `config.py`) | Provisional pending D4 |
| Label threshold | median of training-partition Y1, computed by `preprocess.TargetDiscretiser`; value recorded in the run output | NOT COMPUTED — no data |
| Preprocessing | none beyond the threshold (no scaling, imputation or row/feature removal) | Fixed |
| Model parameters | `config.py` / `models.model_parameters()`; also in the run manifest | Set (DummyClassifier most_frequent; tree max_depth=3, min_samples_leaf=10, random_state=383) |
| Final configuration | run manifest + `reports/technical_report.md` | NOT SET |

## Rules

1. The test set is evaluated once, with a frozen configuration (`train.run_final_evaluation`).
2. The Low/High threshold is computed from training rows only, never from the full dataset or the test set, and is applied unchanged to both partitions.
3. Each run writes a manifest (`manifest.write_run_manifest`) into `artifacts/`.
4. The dataset is pinned by SHA-256 before any experiment; a mismatch stops the run.
5. Every claim in the report maps to a row in `reports/evidence_matrix.csv`.
6. No result, figure or citation is included unless produced by recorded code or verified by a person.

## Procedure to pin the dataset (owner action)

1. Download the dataset manually from the UCI repository (id 242) into `data/raw/`.
2. Compute its hash: `python -c "from cse383_pipeline.provenance import sha256_file; print(sha256_file('data/raw/ENB2012_data.xlsx'))"` (with `src` on `PYTHONPATH`).
3. Record the hash, retrieval date and actual filename in `data/metadata/dataset.json`, set `downloaded` to true, and note who verified it.
