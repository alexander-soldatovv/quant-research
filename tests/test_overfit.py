from itertools import combinations
from math import sqrt

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import kurtosis, norm, rankdata, skew
import pytest

from qr.overfit import cscv, dsr, effective_trials, expected_maximum, hac_mean_t, psr, sharpe


def test_cscv_against_independent_scipy_ranking():
    x = np.random.default_rng(42).normal(size=(80, 6))
    summary, rows = cscv(x, blocks=4)
    expected = []
    for selected in combinations(range(4), 2):
        mask = np.isin(np.arange(80) // 20, selected)
        sr_is = x[mask].mean(axis=0) / x[mask].std(axis=0, ddof=1)
        sr_oos = x[~mask].mean(axis=0) / x[~mask].std(axis=0, ddof=1)
        expected.append(rankdata(sr_oos)[np.argmax(sr_is)])
    assert_allclose(rows.oos_rank, expected)
    assert summary["splits"] == 6
    assert_allclose(summary["pbo"], np.mean(np.asarray(expected) / 7 <= .5))
    # Identical strategies receive average OOS rank and a zero logit.
    tied = np.repeat(x[:, :1], 4, axis=1)
    _, same = cscv(tied, blocks=4)
    assert_allclose(same.oos_rank, 2.5)
    assert_allclose(same.logit, 0)
    with pytest.raises(ValueError):
        cscv(x, blocks=3)


def test_psr_dsr_against_scipy_moments_and_distribution():
    x = np.random.default_rng(12).standard_t(7, 1000) * .01 + .0002
    sr = x.mean() / x.std(ddof=1)
    benchmark = .02
    z = (sr - benchmark) * sqrt(len(x) - 1) / sqrt(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) * sr**2 / 4)
    assert_allclose(psr(x, benchmark)["value"], norm.cdf(z), rtol=1e-12)
    trials = np.linspace(-.1, .2, 32)
    expected = trials.std(ddof=1) * ((1 - np.euler_gamma) * norm.ppf(1 - 1 / 32)
                                   + np.euler_gamma * norm.ppf(1 - 1 / (32 * np.e)))
    assert_allclose(dsr(x, trials, 32)["benchmark_daily"], expected)
    assert dsr(x, trials, 32)["value"] < dsr(x, trials, 1)["value"]
    # Extreme-value approximation checked against the exact max-normal integral.
    exact = quad(lambda z: z * 100 * norm.pdf(z) * norm.cdf(z)**99, -10, 10)[0]
    assert abs(expected_maximum(1, 100) - exact) < .03


def test_effective_trials_extremes_and_hac_matrix_reference():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(500, 4))
    assert_allclose(effective_trials(np.repeat(x[:, :1], 4, axis=1))["estimate"], 1)
    y = x[:, 0] + .1
    centered = y - y.mean()
    # Independent quadratic-form implementation of the Bartlett covariance.
    distance = abs(np.arange(len(y))[:, None] - np.arange(len(y))[None, :])
    kernel = np.maximum(0, 1 - distance / 21)
    se = sqrt(centered @ kernel @ centered) / len(y)
    assert_allclose(hac_mean_t(y, 20), y.mean() / se, rtol=1e-12)
