# Technical Report — Building Energy Efficiency Classification

**Status: pipeline implemented and verified; training-only path exercised; final test evaluation NOT performed.** Results sections remain intentionally blank pending authorization. Every section must be completed from recorded evidence only; do not insert results, figures, or citations that have not been produced or verified.

## 1. Problem and scope
_Question, unit of analysis, Low/High label, and why it matters. State that the data are simulated and that instructor confirmation (D1–D3) status is as recorded in PROJECT_DECISIONS.md._

## 2. Dataset and provenance
_Source, id, DOI, license, retrieval date, SHA-256 (from `data/metadata/dataset.json`)._

## 3. Data inspection, inclusion and exclusion
_Row/column counts, missing values, duplicates; confirm no rows or features were dropped (Y2 not used, not deleted)._

## 4. Label construction
_Training-median threshold value, Low/High rule, class distribution of training and test partitions._

## 5. Material validity risk
_Grouped structure and split leakage (D4); median-split label; how each was assessed and handled._

## 6. Method
_Single seeded split, DummyClassifier baseline, DecisionTreeClassifier with documented complexity controls, evaluation protocol._

## 7. Results
_Class distribution; accuracy, precision, recall, F1 for both models on the same test rows; confusion matrices. Generate with `report.render_results_section` from a real final evaluation._

## 8. Conclusion
_Bounded to the simulated design space; no causal claims; state clearly if the tree does not beat the baseline._

## 9. Limitations
_Simulation labels, small sample, single split and no variability estimate, median-split label, scope confirmations still open._

## 10. Reproducibility
_Seed, environment, configuration, run manifest, commands._

## 11. AI/tool usage and contributions
_See `AI_USAGE.md` and `CONTRIBUTION_LOG.md`._

## References
_Only sources that have been read and verified._
