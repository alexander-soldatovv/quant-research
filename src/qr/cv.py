"""Exact interval purging, including variable horizons and repeated panel dates."""
import numpy as np


def purge_train_indices(starts, ends, train, test, *, embargo=0):
    """Remove closed-interval label overlaps and embargo after EACH test interval.

    starts/ends are numeric time coordinates (e.g. trading-day numbers).
    Embargo is measured in the same units, NOT a fraction of rows. Closed
    boundaries are deliberately conservative. The union is evaluated exactly,
    so noncontiguous shuffled test sets do not collapse into one giant interval.
    """
    starts, ends = np.asarray(starts), np.asarray(ends)
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    if starts.ndim != 1 or ends.shape != starts.shape:
        raise ValueError("starts and ends must be matching vectors")
    if not np.isfinite(starts).all() or not np.isfinite(ends).all() or (ends < starts).any():
        raise ValueError("Invalid label intervals")
    if embargo < 0:
        raise ValueError("Embargo must be nonnegative")
    if not len(test):
        raise ValueError("Empty test fold")
    # Merge forbidden intervals, then binary-search their union for each train row.
    intervals = sorted(zip(starts[test], ends[test] + embargo))
    merged = []
    for lo, hi in intervals:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    left, right = np.asarray(merged).T
    pos = np.searchsorted(left, ends[train], side="right") - 1
    bad = (pos >= 0) & (right[np.maximum(pos, 0)] >= starts[train])
    return train[~bad & ~np.isin(train, test)]


class PurgedKFold:
    """Contiguous folds of unique dates, purged on label intervals, no shuffling.

    Panel rows sharing a start date always belong to the same test fold.
    Future training folds are allowed: this is CV, not a deployable walk-forward
    backtest. The latter is implemented separately in backtest.py.
    """
    def __init__(self, n_splits=5, embargo=0):
        self.n_splits, self.embargo = n_splits, embargo

    def split(self, starts, ends):
        starts, ends = np.asarray(starts), np.asarray(ends)
        dates = np.unique(starts)
        if not 2 <= self.n_splits <= len(dates):
            raise ValueError("Invalid n_splits")
        if np.any(np.diff(starts) < 0):
            raise ValueError("Rows must be sorted by start date")
        for fold in np.array_split(dates, self.n_splits):
            test = np.flatnonzero(np.isin(starts, fold))
            train = np.flatnonzero(~np.isin(starts, fold))
            train = purge_train_indices(starts, ends, train, test, embargo=self.embargo)
            if not len(train):
                raise ValueError("Purging left no training observations")
            yield train, test
