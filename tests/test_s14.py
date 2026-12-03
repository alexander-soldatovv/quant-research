import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from scipy.stats import linregress
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from qr.s14 import (variants, pca_loadings, ou_scores, neutral_weights,
                   ridge_coefficients, al_targets, ml_targets)


def test_grid_and_pca_against_sklearn():
    grid = variants()
    assert len(grid) == len({c["id"] for c in grid}) == 32
    assert sum(c["family"] == "AL" for c in grid) == 16
    r = np.random.default_rng(1).normal(size=(252, 10))
    vol, v = pca_loadings(r, 3)
    z = (r - r.mean(axis=0)) / r.std(axis=0, ddof=1)
    ref = PCA(3, svd_solver="full").fit(z).components_.T
    assert_allclose(v @ v.T, ref @ ref.T, atol=1e-12)
    w = neutral_weights(np.arange(10), vol[:, None] * v)
    assert_allclose(w.sum(), 0, atol=1e-12)
    assert_allclose((vol[:, None] * v).T @ w, 0, atol=1e-12)
    assert abs(w).sum() <= 1 + 1e-12 and max(abs(w)) <= .1 + 1e-12


def test_ou_against_scipy_regression():
    rng = np.random.default_rng(3)
    x = [0.]
    for innovation in rng.normal(0, .01, 500):
        x.append(.002 + .75 * x[-1] + innovation)
    x = np.asarray(x)
    regression = linregress(x[:-1], x[1:])
    residual = x[1:] - regression.intercept - regression.slope * x[:-1]
    variance = residual @ residual / (len(residual) - 2)
    reference = (x[-1] - regression.intercept / (1 - regression.slope)) / np.sqrt(variance / (1 - regression.slope**2))
    assert_allclose(ou_scores(np.diff(x)[:, None]), [reference])


def test_ridge_against_sklearn():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 8, 10))
    y = rng.normal(size=(40, 8))
    ref = Ridge(alpha=.1 * len(y.ravel()), fit_intercept=False).fit(x.reshape(-1, 10), y.ravel())
    assert_allclose(ridge_coefficients(x, y, .1), ref.coef_, atol=1e-12)


def test_causality_and_cold_holdout():
    rng = np.random.default_rng(14)
    r = pd.DataFrame(rng.normal(0, .01, (900, 10)), index=pd.bdate_range("2010-01-01", periods=900))
    grid = variants()
    al = [grid[0]]
    ml = [next(c for c in grid if c["family"] == "ML")]
    cut = 840
    changed = r.copy()
    changed.iloc[cut:] = rng.normal(0, .2, changed.iloc[cut:].shape)
    a, _ = al_targets(r, al)
    b, _ = al_targets(changed, al)
    dates = r.index[r.index >= "2013-01-01"]
    assert_allclose(a[al[0]["id"]][dates <= r.index[cut + 1]], b[al[0]["id"]][dates <= r.index[cut + 1]])
    a, _ = ml_targets(r, ml)
    b, _ = ml_targets(changed, ml)
    assert_allclose(a[ml[0]["id"]][dates <= r.index[cut]], b[ml[0]["id"]][dates <= r.index[cut]])
    j = next(j for j in range(30, 60) if j % ml[0]["rebalance"] != 0)
    reset, _ = ml_targets(r, ml, reset_date=dates[j])
    assert_allclose(reset[ml[0]["id"]][j], 0)
