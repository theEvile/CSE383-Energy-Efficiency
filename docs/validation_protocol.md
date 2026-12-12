# Validation Protocol (PROVISIONAL)

## 1. Leakage prevention

- Split first, then derive anything from data. The Low/High threshold is the median of training Y1 only (`preprocess.TargetDiscretiser.fit_on_split` refuses to fit if training and test indices overlap).
- The same fixed threshold is applied to training and test targets; it is never recomputed on the test set or the full dataset.
- Y1 and Y2 are never features. No feature selection, scaling or imputation is fitted on any data.
- Geometry-grouped split: 12 distinct (X1-X5) groups split 9 train / 3 test; verified cross-partition geometry overlap = 0 (this eliminates the grouped-structure leakage risk entirely; D4 remains about accepting the single-split protocol).

## 2. Baseline

`DummyClassifier(strategy="most_frequent")` is the reference. It is fitted on the same training rows and scored on the same test rows as the tree.

## 3. Fair comparison

One seeded split, one threshold, identical training and test rows for both models. The tree's parameters are fixed in advance (`max_depth=3`, `min_samples_leaf=10`) and are not tuned on test data. There is no model selection step: there are exactly two models.

## 4. Metrics

Accuracy, precision, recall and F1 for the positive class (High), the confusion matrix, and the class distribution of both partitions. With a near-balanced median split accuracy is meaningful, but precision and recall are reported so errors on each class stay visible. Precision/recall/F1 are 0.0 when undefined; the confusion matrix shows why.

## 5. Variability

One split gives one estimate and no variability information. This is stated as a limitation. Repeated or cross-validated evidence is not part of the agreed scope; adding it would be a scope change to discuss with the instructor.

## 6. Final-test isolation

- The test partition is used only by `train.run_final_evaluation`, once, after the configuration is frozen.
- `run_final_evaluation` refuses to run unless `config_frozen=True` is passed explicitly.
- `run_training` reports training-side facts only (threshold, training class distribution, training metrics) and does not label or score test rows.
- If the test result is seen and the configuration changed afterwards, the test result is invalid and must be disclosed.

## 7. Reporting

- State the simulated-data limitation, the split strategy and its validity risk.
- No causal claims. Every number traces to a row in `reports/evidence_matrix.csv`.
