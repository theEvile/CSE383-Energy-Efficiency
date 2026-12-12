# Project Decisions

## Agreed direction (instructor confirmation PENDING)

- **Project:** Building Energy Efficiency Classification
- **Dataset:** UCI Energy Efficiency (ENB2012), dataset id 242, DOI 10.24432/C51307
- **Features:** X1–X8
- **Label source:** Y1 (heating load)
- **Task:** binary classification, classes **Low** and **High** (High is the positive class)
- **Threshold:** median of Y1 over the **training partition only**; Low if Y1 <= threshold, High if Y1 > threshold; the same fixed threshold is applied to training and test targets
- **Split:** geometry-grouped holdout -- whole X1-X5 geometry groups are assigned to one partition; seed 383, test fraction 0.25 (12 groups -> 9 train / 3 test)
- **Baseline:** `DummyClassifier` (`strategy="most_frequent"`)
- **Main model:** `DecisionTreeClassifier`, `max_depth=3`, `min_samples_leaf=10`, fixed (not tuned)
- **Evaluation:** one seeded geometry-grouped split; both models scored once on the same held-out rows; test set untouched until final evaluation
- **Main model:** `DecisionTreeClassifier`, `max_depth=3`, `min_samples_leaf=10`, fixed (not tuned)
- **Evaluation:** accuracy, precision, recall, F1, confusion matrix, class distribution; one seeded train/test split; test set untouched until final evaluation
- **Not used:** Y2 (cooling load) as a feature or label; clustering or other methods
- **Nature of data:** simulated building configurations and calculated loads, not real-world metered consumption

This is the owner's agreed direction. It does **not** count as course-approved until the
confirmations below are received, recorded here, and entered in `Decisions` in
`src/cse383_pipeline/config.py`.

## Pending confirmations

| ID | Decision | Status |
|---|---|---|
| D1 | Confirm that binary classification built from a median split of Y1 is accepted under Track S (supervised classification/prediction). | HOLD — OWNER/INSTRUCTOR CONFIRMATION REQUIRED |
| D2 | Confirm that `DummyClassifier` and `DecisionTreeClassifier` are covered by the approved syllabus. | HOLD — OWNER/INSTRUCTOR CONFIRMATION REQUIRED |
| D3 | Confirm whether any additional LO3 unsupervised evidence is expected for a Track S project. | HOLD — OWNER/INSTRUCTOR CONFIRMATION REQUIRED |
| D4 | Accept (or change) the single geometry-grouped holdout split (whole X1-X5 geometry groups; one test estimate; no variability estimate). | HOLD -- OWNER/INSTRUCTOR CONFIRMATION REQUIRED |

D1–D3 come from the project brief; D4 was added by the scaffold because it affects the
validity of every reported number.

Rules while these are open:

- Do not add clustering or other methods only to make the project look more advanced.
- Use only methods inside the approved syllabus unless the instructor approves an extension.
- Training code refuses to run while any gate is closed (`require_decisions_resolved`).

## Engineering decisions already implemented (do not require instructor approval)

Technical choices made in source code and verified by tests; changeable but current:

- Geometry identity for the split is the exact tuple (X1, X2, X3, X4, X5); 12 distinct groups -> 9 train / 3 test with seed 383 and test fraction 0.25. Verified overlap: 0.
- Threshold fitted on training-partition Y1 only via `preprocess.TargetDiscretiser`.
- Y2 is neither feature nor label.
- Fixed model parameters: DummyClassifier most_frequent; DecisionTreeClassifier gini, max_depth=3, min_samples_leaf=10, random_state=383.
- Final test evaluation gated on `config_frozen=True` (`train.run_final_evaluation`).

## Material validity risks

1. **Grouped structure.** The dataset is documented as 768 simulated configurations built from a small number of base building shapes. If rows from the same shape fall in both partitions, a random split can give optimistic scores that will not generalise to new designs. To be assessed after the data is inspected (D4).
2. **Median-split label.** The label is a discretisation of a continuous quantity. Rows near the threshold are almost arbitrary, so some errors are unavoidable, and the classes are balanced only approximately (ties fall in Low). The result describes Low-versus-High within this simulated design space, not energy use in real buildings.
3. **Single split.** One test estimate carries no variability information.

## Decision log

| Date | Decision | Source of confirmation | Recorded by |
|---|---|---|---|
| _(none yet)_ | | | |
