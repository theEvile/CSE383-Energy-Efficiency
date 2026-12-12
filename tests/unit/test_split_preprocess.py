import pytest

from cse383_pipeline.preprocess import (
    LeakageError,
    NotFittedError,
    TargetDiscretiser,
    assert_disjoint,
    discretise,
    median_threshold,
)
from cse383_pipeline.split import train_test_indices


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
