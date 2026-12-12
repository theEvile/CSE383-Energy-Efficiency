# Methodology (PROVISIONAL)

Pending confirmations D1–D4 in `PROJECT_DECISIONS.md`.

## Question and unit of analysis

- **Unit of analysis:** one simulated building configuration (one row).
- **Question:** can a simple decision tree tell Low from High heating-load buildings, from design parameters X1–X8, better than a baseline that always predicts the majority class?
- **Scope limit:** the data are simulated; conclusions apply to the simulated design space, not to metered consumption in occupied buildings, and are predictive, not causal.

## Label construction

1. Split the 12 distinct (X1-X5) geometry groups once into training (9) and test (3) partitions (seeded, `config.SEED = 383`, test fraction 0.25). Whole groups are kept on one side; no group appears in both partitions.
2. Threshold = median of Y1 over the **training** rows only.
3. Low if Y1 <= threshold; High if Y1 > threshold (High is the positive class).
4. The same threshold labels both training and test rows. The test set never influences it.

## Inclusion and exclusion

- All rows and features X1–X8 are used as they are. Missing values or type problems stop the run (`validate.py`); nothing is dropped or imputed silently. Any later exclusion must be justified and logged.
- Y1 is used only to build the label and is not a feature. Y2 (cooling load) is neither feature nor label: it is a second output of the same simulation and would be a form of leakage. It stays in the raw file and is not deleted.
- No feature scaling: decision trees do not need it, so there is no preprocessing to fit besides the threshold.

## Models

- **Baseline:** `DummyClassifier(strategy="most_frequent")`.
- **Main model:** `DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=10, random_state=383)`.
- **Complexity controls:** a shallow depth and a minimum leaf size limit overfitting on a few hundred rows and keep the tree readable and easy to defend. Values are fixed in `config.py` before any test evaluation and are not tuned on the test set. If they are changed, the change and its training-data-only reason must be recorded before the test set is used.
- No other algorithm is used.

## Evaluation

- Metrics on the test set: accuracy, precision, recall, F1 (positive class High), confusion matrix (rows actual, columns predicted).
- Report class distribution for training and test partitions.
- Both models are scored on exactly the same test rows, once, after the configuration is frozen.
- Compare the tree with the baseline; report where it does not help.

## Risks and limitations

- Grouped structure may make the random split optimistic (D4).
- Simulation-derived values: no real-world measurement noise.
- Small dataset (verified 768 rows, 12 geometries): a single test estimate is uncertain, and no variability estimate is produced.
- The median-split label hides magnitude and makes rows near the threshold hard to classify.
- No causal claims from tree splits or feature use.

## Not planned

Clustering or other unsupervised methods are not included unless D3 says they are required.
