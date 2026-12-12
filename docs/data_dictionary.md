# Data Dictionary (UCI Energy Efficiency / ENB2012) -- VERIFIED

Source: UCI Machine Learning Repository, Energy Efficiency (ENB2012), id 242,
DOI 10.24432/C51307, CC BY 4.0. Original study DOI 10.1016/j.enbuild.2012.03.003.

**Verified against the downloaded file.** The dataset has been obtained, hashed, and inspected; the column set, dimensions, value finiteness, and geometry counts below are confirmed (see `data/metadata/dataset.json` -> `verified_details`).

## Nature of the data

Simulated building configurations with calculated heating and cooling loads. Not
real-world metered consumption from occupied buildings.

## Verified size

768 rows, 10 columns total: 8 input features (X1-X8) + 2 responses (Y1, Y2).
All values finite; 0 missing values; 0 duplicate rows; 12 distinct base geometries on (X1, X2, X3, X4, X5); 768 distinct full configurations on X1-X8.

## Columns

| Column | Documented meaning | Role | Verified against file? |
|---|---|---|---|
| X1 | Relative compactness | feature | Yes |
| X2 | Surface area | feature | No |
| X3 | Wall area | feature | No |
| X4 | Roof area | feature | No |
| X5 | Overall height | feature | No |
| X6 | Orientation | feature (possibly categorical in meaning) | Yes |
| X7 | Glazing area | feature | No |
| X8 | Glazing area distribution | feature (possibly categorical in meaning) | No |
| Y1 | Heating load | **source of the Low/High label** (not a feature) | Yes |
| Y2 | Cooling load | not a feature, not the label; kept in the raw file, not deleted | Yes |

## Derived label (defined by this project, not in the dataset)

| Column | Definition |
|---|---|
| `label` | Low if Y1 <= T, High if Y1 > T, where T is the median of Y1 over the **training partition only**. High is the positive class. Computed in memory; the raw file is never modified. |

## Verification outcome

- Actual column names: X1-X8, Y1, Y2 (10 columns). Confirmed.
- X6 (orientation) and X8 (glazing area distribution) are numeric-coded in the file; decision trees treat them as numeric columns as-is. Confirmed.
- Missing values: 0. Duplicate rows: 0. Confirmed.
- Grouped structure: 12 distinct (X1-X5) base geometries, each contributing 64 rows; 768 distinct full X1-X8 configurations. Confirmed.
- Class balance of the derived label is not fixed in the data: it depends on the training-partition median and is observed only at run time.
