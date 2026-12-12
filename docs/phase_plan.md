# Phase Plan

## Phase 1 — local scaffold (this generator)

- Project structure, documentation templates, starter modules, tests, SHA-256 manifest.
- No dataset download, training, dependency installation, Git or GitHub operations.

## Phase 2 — repository, environment, CI (separate task, owner-approved)

- Owner reviews the scaffold and creates the private GitHub repository.
- Git initialisation and first push.
- Python runtime choice and dependency compatibility check (Windows Python 3.11.9 is installed).
- Dependency lock file and security audit.
- Optional separate repo-scoped self-hosted runner with its own unique name, label, directory and service; any existing runner or workflow elsewhere stays untouched.
- Enable CI triggers and run the full CI baseline.

## Phase 3 — decisions and data

- Resolve D1–D4 with the instructor or owner; update `PROJECT_DECISIONS.md` and `config.py`.
- Download the dataset manually; pin SHA-256; verify the data dictionary.
- Run validation and inspect grouped structure and duplicates.

## Phase 4 — fit and evaluate

- Fit DummyClassifier and DecisionTreeClassifier on the training partition (threshold from training Y1 only).
- Freeze the configuration; score both models once on the same test rows.

## Phase 5 — reporting and defence

- Complete `reports/technical_report.md`, evidence matrix, contribution log and AI usage disclosure.
- Prepare demo and defence; every member can explain their owned parts.
