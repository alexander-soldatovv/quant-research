import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from sklearn.decomposition import PCA
from qr.risk import fit_risk, bias_statistics


def history():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(400, 3)) @ rng.normal(size=(3, 10)) + rng.normal(size=(400, 10))*.5
    return pd.DataFrame(x*.01, index=pd.bdate_range("2010-01-01", periods=400))


def test_matches_sklearn_pca_plus_specific_variances():
    h = history()
    model = fit_risk(h, h.index[-1] + pd.Timedelta(days=1), n_factors=3, volatility_halflife=None)
    vol = h.std(ddof=1).to_numpy()
    z = (h - h.mean()) / vol
    pca = PCA(n_components=3, svd_solver="full").fit(z)
    common = pca.components_.T @ np.diag(pca.explained_variance_) @ pca.components_
    residual = z.to_numpy() - pca.inverse_transform(pca.transform(z))
    reference = (common + np.diag(residual.var(axis=0, ddof=1))) * np.outer(vol, vol)
    assert_allclose(model.covariance, reference, atol=1e-14)
    assert np.linalg.eigvalsh(model.covariance).min() > 0
    assert_allclose(np.diag(model.covariance), h.var(ddof=1), atol=1e-14)


def test_no_future_dates_allowed():
    h = history()
    with pytest.raises(ValueError, match="before"):
        fit_risk(h, h.index[-1])
    with pytest.raises(ValueError, match="before"):
        fit_risk(h, h.index[-5])


def test_bias_known_distribution():
    rng = np.random.default_rng(5)
    forecast = np.full((20000, 4), .01**2)
    realized = rng.normal(0, .01, size=forecast.shape)
    assert_allclose(bias_statistics(realized, forecast), np.ones(4), atol=.02)
    assert_allclose(bias_statistics(realized, forecast/4), np.ones(4)*2, atol=.04)


def test_ewma_and_volatility_reference():
    h = history()
    model = fit_risk(h, "2012-01-01", n_factors=3)
    weights = .5**(np.arange(len(h)-1, -1, -1)/20)
    weights /= weights.sum()
    center = h.to_numpy() - weights @ h.to_numpy()
    variance = weights @ center**2 / (1-weights@weights)
    assert_allclose(np.diag(model.covariance), variance, atol=1e-14)
    w = np.arange(10)/100
    assert_allclose(model.volatility(w), np.sqrt(w@model.covariance@w))
