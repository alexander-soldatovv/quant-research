import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from sklearn.model_selection import KFold
from qr.cv import PurgedKFold, purge_train_indices


def test_matches_sklearn_for_point_labels_no_embargo():
    s = np.arange(103)
    for (a,b), (c,d) in zip(PurgedKFold(5).split(s,s), KFold(5).split(s)):
        assert_array_equal(a,c)
        assert_array_equal(b,d)


@pytest.mark.parametrize("seed", range(10))
def test_against_pandas_interval_library(seed):
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.integers(0, 150, 100))
    ends = starts + rng.integers(0, 12, len(starts))
    test = rng.choice(len(starts), 17, replace=False)
    train = np.setdiff1d(np.arange(len(starts)), test)
    embargo = 3
    intervals = pd.IntervalIndex.from_arrays(starts[train], ends[train], closed="both")
    bad = np.zeros(len(train), dtype=bool)
    for i in test:
        bad |= intervals.overlaps(pd.Interval(starts[i], ends[i]+embargo, closed="both"))
    actual = purge_train_indices(starts, ends, train, test, embargo=embargo)
    assert_array_equal(actual, train[~bad])


def test_panel_dates_and_all_pairs_disjoint():
    s = np.repeat(np.arange(100), 4)
    e = s + 5
    seen = []
    for train, test in PurgedKFold(5, embargo=2).split(s,e):
        assert not ((s[train,None] <= e[test]) & (e[train,None] >= s[test])).any()
        assert not ((s[train,None] > e[test]) & (s[train,None] <= e[test]+2)).any()
        assert not np.intersect1d(s[train], s[test]).size
        seen.extend(test)
    assert_array_equal(np.sort(seen), np.arange(len(s)))


def test_inclusive_boundary_and_embargo():
    s = np.arange(20)
    e = s + 5
    # Test [8,13]; train ending at 8 is removed; starts 14,15 embargoed.
    got = purge_train_indices(s,e,np.r_[0:8,9:20],[8],embargo=2)
    assert_array_equal(got, [0,1,2,16,17,18,19])


def test_bad_intervals_rejected():
    with pytest.raises(ValueError):
        list(PurgedKFold().split(np.arange(10), np.arange(10)-1))
