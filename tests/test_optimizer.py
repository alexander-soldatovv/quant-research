import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from qr.optimizer import optimize


def test_unconstrained_analytic():
    rng = np.random.default_rng(12)
    a = rng.normal(size=(12, 12))
    cov = a.T @ a + np.eye(12)
    alpha = rng.normal(size=12)
    result = optimize(alpha, cov, gamma=2, kappa=0, dollar_neutral=False,
                      gross_limit=None, position_limit=None)
    assert_allclose(result.weights, np.linalg.solve(cov, alpha) / 4, atol=1e-8)


def test_l1_soft_threshold_analytic():
    alpha = np.array([.01, -.005, .0001])
    diag = np.array([.1, .2, .3])
    actual = optimize(alpha, np.diag(diag), gamma=2, kappa=.002,
                      dollar_neutral=False, gross_limit=None, position_limit=None)
    expected = np.sign(alpha) * np.maximum(abs(alpha) - .002, 0) / (4 * diag)
    assert_allclose(actual.weights, expected, atol=1e-6)


def test_constrained_vs_independent_scipy_epigraph():
    rng = np.random.default_rng(4)
    n = 8
    a = rng.normal(size=(n, n))
    cov = (a.T @ a + np.eye(n)) * .01
    alpha = rng.normal(size=n) * .1
    prev = np.linspace(-.04, .04, n)
    beta = rng.uniform(.5, 1.5, n)
    actual = optimize(alpha, cov, prev, gamma=3, kappa=.004, beta=beta,
                      gross_limit=.6, position_limit=.12)
    # Independent epigraph QP in SciPy: variables [w, |w-prev|, |w|].
    def fun(x):
        w, u = x[:n], x[n:2*n]
        return -alpha @ w + 3*w @ cov @ w + .004*u.sum()
    constraints = [
        {"type": "eq", "fun": lambda x: np.array([x[:n].sum(), beta @ x[:n]])},
        {"type": "ineq", "fun": lambda x: np.r_[
            x[n:2*n] - (x[:n]-prev), x[n:2*n] + (x[:n]-prev),
            x[2*n:] - x[:n], x[2*n:] + x[:n], .6 - x[2*n:].sum()]},
    ]
    result = minimize(fun, np.r_[np.zeros(n), abs(prev), np.zeros(n)], method="SLSQP",
                      bounds=[(-.12, .12)]*n + [(0, None)]*(2*n),
                      constraints=constraints, options={"ftol": 1e-12, "maxiter": 1000})
    assert result.success, result.message
    assert_allclose(actual.weights, result.x[:n], atol=2e-5)
    assert abs(actual.weights.sum()) < 1e-8
    assert abs(beta @ actual.weights) < 1e-8
    assert abs(actual.weights).sum() <= .6 + 1e-8
    assert abs(actual.weights).max() <= .12 + 1e-8


def test_cost_reduces_trading():
    alpha = np.array([.002, -.002, .001, -.001])
    cov = np.eye(4)*.01
    low = optimize(alpha, cov, kappa=0)
    high = optimize(alpha, cov, kappa=.003)
    assert abs(high.weights).sum() < abs(low.weights).sum() * .01


@pytest.mark.parametrize("cov", [np.array([[1., 2.], [0., 1.]]), np.diag([1., -1.])])
def test_invalid_covariance(cov):
    with pytest.raises(ValueError):
        optimize([.1, .2], cov)
