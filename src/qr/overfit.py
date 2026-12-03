"""CSCV and PSR/DSR from their definitions, without a ready-made implementation."""
from itertools import combinations
from math import erf, exp, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd


def sharpe(x):
    x = np.asarray(x, dtype=float)
    std = x.std(axis=0, ddof=1)
    return np.divide(x.mean(axis=0), std, out=np.zeros_like(std), where=std > 1e-14)


def cscv(returns, blocks=10):
    """All balanced combinations; rank 1 is worst; half credit for exact ties.

    PBO uses lambda <= 0, including an exact median as in the paper. Odd-sized
    grids can therefore differ slightly from a 50% random-rank baseline.
    All dates are used; np.array_split allows block lengths to differ by one.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or blocks < 2 or blocks % 2 or len(x) < blocks * 2:
        raise ValueError("Need a finite panel, >=2 variants and even blocks")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite returns")
    chunks = np.array_split(np.arange(len(x)), blocks)
    rows = []
    for selected in combinations(range(blocks), blocks // 2):
        train = np.concatenate([chunks[b] for b in selected])
        test = np.concatenate([chunks[b] for b in range(blocks) if b not in selected])
        ins, oos = sharpe(x[train]), sharpe(x[test])
        winner = int(np.argmax(ins))  # Frozen column order breaks IS ties.
        score = oos[winner]
        rank = 1 + np.sum(oos < score) + (np.sum(oos == score) - 1) / 2
        omega = rank / (x.shape[1] + 1)
        logit = float(np.log(omega / (1 - omega)))
        rows.append(dict(is_blocks=",".join(map(str, selected)), winner=winner,
                         is_sharpe=float(ins[winner] * sqrt(252)),
                         oos_sharpe=float(score * sqrt(252)), oos_rank=float(rank),
                         logit=logit, overfit=bool(logit <= 0), oos_loss=bool(x[test, winner].mean() < 0)))
    frame = pd.DataFrame(rows)
    return dict(pbo=float(frame.overfit.mean()), splits=len(frame), blocks=blocks,
                oos_loss_rate=float(frame.oos_loss.mean())), frame


def expected_maximum(sr_std, trials):
    if trials < 1 or sr_std < 0:
        raise ValueError("Invalid trial count or Sharpe dispersion")
    if trials == 1 or sr_std == 0:
        return 0.0
    gamma = 0.5772156649015329
    normal = NormalDist()
    return sr_std * ((1 - gamma) * normal.inv_cdf(1 - 1 / trials)
                     + gamma * normal.inv_cdf(1 - 1 / (trials * exp(1))))


def psr(returns, benchmark=0.0):
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all() or x.std() < 1e-14:
        raise ValueError("Need >=4 finite, nonconstant returns")
    sr = float(sharpe(x))
    centered = (x - x.mean()) / x.std(ddof=0)
    skew, kurtosis = float(np.mean(centered**3)), float(np.mean(centered**4))
    denominator = 1 - skew * sr + (kurtosis - 1) * sr**2 / 4
    if denominator <= 0:
        raise ValueError("Invalid Sharpe variance")
    z = (sr - benchmark) * sqrt(len(x) - 1) / sqrt(denominator)
    return dict(value=(1 + erf(z / sqrt(2))) / 2, z=z, daily_sharpe=sr,
                benchmark_daily=benchmark, observations=len(x), skew=skew, kurtosis=kurtosis)


def dsr(returns, trial_sharpes, trials):
    dispersion = float(np.std(trial_sharpes, ddof=1))
    result = psr(returns, expected_maximum(dispersion, trials))
    return dict(result, independent_trials=float(trials), trial_sharpe_std=dispersion)


def effective_trials(returns):
    """Appendix A.3 interpolation, diagnostic rather than known independence."""
    c = np.corrcoef(np.asarray(returns), rowvar=False)
    m = c.shape[0]
    rho = float((c.sum() - m) / (m * (m - 1)))
    return dict(mean_correlation=rho, estimate=float(np.clip(rho + (1 - rho) * m, 1, m)))


def hac_mean_t(returns, lags=20):
    """Newey-West/Bartlett long-run variance; no finite-sample correction."""
    x = np.asarray(returns, dtype=float)
    centered = x - x.mean()
    long_run = centered @ centered / len(x)
    for lag in range(1, min(lags + 1, len(x))):
        long_run += 2 * (1 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / len(x)
    return float(x.mean() / sqrt(long_run / len(x))) if long_run > 0 else 0.0
