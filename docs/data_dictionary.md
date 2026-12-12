# Data Dictionary (candidate dataset — UNVERIFIED)

Source: UCI Machine Learning Repository, Energy Efficiency (ENB2012), id 242,
DOI 10.24432/C51307, CC BY 4.0. Original study DOI 10.1016/j.enbuild.2012.03.003.

**Nothing in this file has been checked against the actual file.** The data has not been
downloaded. The details below come from the published dataset documentation as recalled
when this scaffold was written and must be confirmed against the downloaded file before use.

## Nature of the data

Simulated building configurations with calculated heating and cooling loads. Not
real-world metered consumption from occupied buildings.

## Expected size (unverified)

768 rows, 8 input columns, 2 response columns.

## Columns

| Column | Documented meaning (unverified) | Role | Verified against file? |
|---|---|---|---|
| X1 | Relative compactness | feature | No |
| X2 | Surface area | feature | No |
| X3 | Wall area | feature | No |
| X4 | Roof area | feature | No |
| X5 | Overall height | feature | No |
| X6 | Orientation | feature (possibly categorical in meaning) | No |
| X7 | Glazing area | feature | No |
| X8 | Glazing area distribution | feature (possibly categorical in meaning) | No |
| Y1 | Heating load | **source of the Low/High label** (not a feature) | No |
| Y2 | Cooling load | not a feature, not the label; kept in the raw file, not deleted | No |

## Derived label (defined by this project, not in the dataset)

| Column | Definition |
|---|---|
| `label` | Low if Y1 <= T, High if Y1 > T, where T is the median of Y1 over the **training partition only**. High is the positive class. Computed in memory; the raw file is never modified. |

## To verify after download

- Actual column names, order, dtypes and units.
- Whether X6 and X8 are categorical or ordinal in meaning (trees use them as numeric columns as-is).
- Class balance of the derived label (ties at the threshold fall in Low).
- Missing values, duplicate rows, value ranges, and the number of distinct values per column.
- Grouped structure (how many distinct base shapes the rows come from).
