"""Explicit convex portfolio construction; CVXPY is the requested solver DSL."""
from dataclasses import dataclass
from time import perf_counter

import cvxpy as cp
import numpy as np


@dataclass
class OptimizationResult:
    weights: np.ndarray
    objective: float
    status: str
    elapsed_seconds: float


def optimize(alpha, covariance, previous=None, *, gamma=10.0, kappa=0.001,
             beta=None, dollar_neutral=True, position_limit=0.05, gross_limit=1.0):
    """Maximize alpha'w - gamma*w'Sigma*w - kappa*||w-previous||_1.

    Inputs use daily decimal-return units. Weights are fractions of NAV.
    Set dollar_neutral=False, position_limit=None, gross_limit=None and
    kappa=0 for the unconstrained analytic test. A beta vector enables beta'w=0.
    Gross is an upper bound, never an equality or a post-solve renormalization.
    """
    started = perf_counter()
    alpha = np.asarray(alpha, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    n = len(alpha)
    previous = np.zeros(n) if previous is None else np.asarray(previous, dtype=float)
    if alpha.shape != (n,) or cov.shape != (n, n) or previous.shape != (n,):
        raise ValueError("Incompatible alpha, covariance or previous weights")
    if not all(np.isfinite(x).all() for x in (alpha, cov, previous)):
        raise ValueError("Inputs must be finite")
    if gamma <= 0 or kappa < 0:
        raise ValueError("gamma must be positive and kappa nonnegative")
    if not np.allclose(cov, cov.T, atol=1e-12) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("Covariance must be symmetric positive semidefinite")
    if position_limit is not None and position_limit <= 0:
        raise ValueError("position_limit must be positive")
    if gross_limit is not None and gross_limit <= 0:
        raise ValueError("gross_limit must be positive")
    w = cp.Variable(n)
    constraints = []
    if dollar_neutral:
        constraints.append(cp.sum(w) == 0)
    if beta is not None:
        beta = np.asarray(beta, dtype=float)
        if beta.shape != (n,) or not np.isfinite(beta).all():
            raise ValueError("Invalid beta")
        constraints.append(beta @ w == 0)
    if position_limit is not None:
        constraints += [w <= position_limit, w >= -position_limit]
    if gross_limit is not None:
        constraints.append(cp.norm1(w) <= gross_limit)
    utility = alpha @ w - gamma * cp.quad_form(w, cp.psd_wrap(cov))
    if kappa:
        utility -= kappa * cp.norm1(w - previous)
    # Daily decimal objectives are tiny; scaling improves conic numerics without
    # changing the optimum or silently accepting optimal_inaccurate statuses.
    objective_scale = 10000.0
    problem = cp.Problem(cp.Maximize(objective_scale * utility), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-8, tol_feas=1e-9,
                  tol_gap_rel=1e-8, max_iter=200)
    if problem.status != cp.OPTIMAL or w.value is None:
        raise RuntimeError(f"Optimizer failed: {problem.status}")
    weights = np.asarray(w.value).ravel()
    if dollar_neutral and abs(weights.sum()) > 1e-7:
        raise RuntimeError("Dollar-neutrality violation")
    if beta is not None and abs(beta @ weights) > 1e-7:
        raise RuntimeError("Beta-neutrality violation")
    if position_limit is not None and abs(weights).max() > position_limit + 1e-7:
        raise RuntimeError("Position limit violation")
    if gross_limit is not None and abs(weights).sum() > gross_limit + 1e-7:
        raise RuntimeError("Gross limit violation")
    return OptimizationResult(weights, float(problem.value / objective_scale), problem.status,
                              perf_counter() - started)
