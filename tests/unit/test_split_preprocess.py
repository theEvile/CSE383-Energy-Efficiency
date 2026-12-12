import pandas as pd
import pytest

from cse383_pipeline.preprocess import (
    LeakageError,
    NotFittedError,
    TargetDiscretiser,
    assert_disjoint,
    discretise,
    median_threshold,
)
from cse383_pipeline.split import (
    geometry_group_train_test_indices,
    train_test_indices,
)


def test_split_reproducible_disjoint_and_complete():
    a = train_test_indices(100, 0.2, seed=383)
    assert a == train_test_indices(100, 0.2, seed=383)
    train, test = a
    assert len(test) == 20 and not set(train) & set(test)
    assert sorted(train + test) == list(range(100))
    assert a != train_test_indices(100, 0.2, seed=7)


@pytest.mark.parametrize("n,ts", [(1, 0.2), (10, 0.0), (10, 1.0)])
def test_split_rejects_bad_arguments(n, ts):
    with pytest.raises(ValueError):
        train_test_indices(n, ts)


def test_median_threshold_odd_and_even():
    assert median_threshold([3.0, 1.0, 2.0]) == 2.0
    assert median_threshold([1.0, 2.0, 3.0, 4.0]) == 2.5
    with pytest.raises(ValueError):
        median_threshold([])


def test_values_equal_to_threshold_are_low():
    assert discretise([1.0, 2.0, 2.0001], 2.0) == ["Low", "Low", "High"]


def test_threshold_comes_from_training_rows_only():
    y = [1.0, 2.0, 3.0, 4.0, 100.0, 200.0]
    disc = TargetDiscretiser().fit_on_split(y, [0, 1, 2, 3], [4, 5])
    assert disc.threshold == 2.5  # test values 100/200 had no influence


def test_changing_test_targets_never_changes_threshold():
    y1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y2 = y1[:4] + [-999.0, 999.0]
    t1 = TargetDiscretiser().fit_on_split(y1, [0, 1, 2, 3], [4, 5]).threshold
    t2 = TargetDiscretiser().fit_on_split(y2, [0, 1, 2, 3], [4, 5]).threshold
    assert t1 == t2


def test_same_fixed_threshold_applied_to_train_and_test():
    y = [1.0, 2.0, 3.0, 4.0, 10.0, 0.0]
    disc = TargetDiscretiser().fit_on_split(y, [0, 1, 2, 3], [4, 5])
    assert disc.transform(y) == ["Low", "Low", "High", "High", "High", "Low"]


def test_discretiser_requires_fit_first():
    with pytest.raises(NotFittedError):
        TargetDiscretiser().transform([1.0])


def test_overlap_between_fit_and_held_out_is_blocked():
    with pytest.raises(LeakageError):
        assert_disjoint([0, 1, 2], [2, 3])
    with pytest.raises(LeakageError):
        TargetDiscretiser().fit_on_split([1.0, 2.0, 3.0], [0, 1, 2], [2])


# ---------- geometry-grouped split tests ----------


def _synthetic_geometry_frame(n_groups: int = 12, rows_per_group: int = 4) -> pd.DataFrame:
    rows = []
    for g in range(n_groups):
        for _ in range(rows_per_group):
            rows.append(
                {
                    "X1": float(g + 1),
                    "X2": float((g + 1) * 2),
                    "X3": float((g + 1) * 3),
                    "X4": float((g + 1) * 4),
                    "X5": float((g + 1) * 5),
                    "Y1": float(g),
                }
            )
    return pd.DataFrame(rows)


def test_geometry_split_deterministic():
    df = _synthetic_geometry_frame()
    a = geometry_group_train_test_indices(df, seed=383)
    b = geometry_group_train_test_indices(df, seed=383)
    assert a == b


def test_geometry_split_selects_three_of_twelve():
    df = _synthetic_geometry_frame(12)
    _, _, test_keys = geometry_group_train_test_indices(df, test_size=0.25, seed=383)
    assert len(test_keys) == 3


def test_geometry_split_covers_every_row_exactly_once():
    df = _synthetic_geometry_frame()
    train_idx, test_idx, _ = geometry_group_train_test_indices(df, seed=383)
    assert sorted(train_idx + test_idx) == list(range(len(df)))


def test_geometry_split_no_row_index_overlap():
    df = _synthetic_geometry_frame()
    train_idx, test_idx, _ = geometry_group_train_test_indices(df, seed=383)
    assert set(train_idx).isdisjoint(test_idx)


def test_geometry_split_no_geometry_overlap():
    df = _synthetic_geometry_frame()
    cols = ["X1", "X2", "X3", "X4", "X5"]
    train_idx, test_idx, _ = geometry_group_train_test_indices(df, seed=383)
    train_g = {tuple(df.iloc[i][cols]) for i in train_idx}
    test_g = {tuple(df.iloc[i][cols]) for i in test_idx}
    assert train_g.isdisjoint(test_g)


def test_geometry_split_all_rows_of_selected_geometry_in_test():
    df = _synthetic_geometry_frame()
    cols = ["X1", "X2", "X3", "X4", "X5"]
    train_idx, test_idx, test_keys = geometry_group_train_test_indices(df, seed=383)
    key_set = set(test_keys)
    for i, row in df.iterrows():
        key = tuple(float(row[c]) for c in cols)
        if key in key_set:
            assert i in test_idx
        else:
            assert i in train_idx


def test_geometry_split_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["X1", "X2", "X3", "X4", "X5"])
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df)


def test_geometry_split_rejects_missing_columns():
    df = _synthetic_geometry_frame().drop(columns=["X3"])
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df)


def test_geometry_split_rejects_duplicate_geometry_columns():
    df = _synthetic_geometry_frame()
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df, geometry_columns=("X1", "X1"))


def test_geometry_split_rejects_nan():
    df = _synthetic_geometry_frame()
    df.loc[0, "X1"] = float("nan")
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df)


def test_geometry_split_rejects_infinity():
    df = _synthetic_geometry_frame()
    df.loc[0, "X1"] = float("inf")
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df)


def test_geometry_split_rejects_non_numeric():
    df = _synthetic_geometry_frame()
    df["X1"] = df["X1"].astype(str)
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df)


def test_geometry_split_requires_two_distinct_groups():
    df = _synthetic_geometry_frame(n_groups=1, rows_per_group=4)
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")])
def test_geometry_split_rejects_invalid_test_size(bad):
    df = _synthetic_geometry_frame()
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df, test_size=bad)


@pytest.mark.parametrize("bad", [True, False, 3.5, "383", None])
def test_geometry_split_rejects_invalid_seed(bad):
    df = _synthetic_geometry_frame()
    with pytest.raises(ValueError):
        geometry_group_train_test_indices(df, seed=bad)
