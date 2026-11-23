"""PCA factors plus diagonal specific risk, estimated only on supplied history."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RiskModel:
    covariance: np.ndarray
    loadings: np.ndarray
    factor_variances: np.ndarray
    specific_variances: np.ndarray
    mean: np.ndarray
    beta: np.ndarray
    fitted_through: pd.Timestamp
    forecast_date: pd.Timestamp

    def volatility(self, weights):
        w = np.asarray(weights)
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", w, self.covariance, w), 0))


def fit_risk(history: pd.DataFrame, forecast_date, *, n_factors=5,
             volatility_halflife=20) -> RiskModel:
    """Fit PCA on sample correlation; scale risk with past-only EWMA volatility.

    history must end strictly before forecast_date. Dates are information dates:
    the forecast is for the next close-to-close return. None halflife uses sample
    volatility, allowing an independent sklearn PCA equivalence test.
    """
    forecast_date = pd.Timestamp(forecast_date)
    if not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("history needs a DatetimeIndex")
    if not history.index.is_monotonic_increasing or history.index.has_duplicates:
        raise ValueError("history dates must be sorted and unique")
    if len(history) < 3 or history.index[-1] >= forecast_date:
        raise ValueError("Risk history must end before forecast date")
    x = history.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not 1 <= n_factors < min(x.shape):
        raise ValueError("Invalid history or n_factors")
    mean = x.mean(axis=0)
    sample_vol = x.std(axis=0, ddof=1)
    if (sample_vol <= 0).any():
        raise ValueError("Constant return series")
    z = (x - mean) / sample_vol
    corr = z.T @ z / (len(z) - 1)
    values, vectors = np.linalg.eigh(corr)
    order = np.argsort(values)[::-1][:n_factors]
    factors = np.maximum(values[order], 0)
    vectors = vectors[:, order]
    common = (vectors * factors) @ vectors.T
    specific = np.maximum(np.diag(corr - common), 1e-10)
    if volatility_halflife is None:
        vol = sample_vol
    else:
        if volatility_halflife <= 0:
            raise ValueError("volatility_halflife must be positive")
        weights = 0.5 ** (np.arange(len(x) - 1, -1, -1) / volatility_halflife)
        weights /= weights.sum()
        centered = x - weights @ x
        vol = np.sqrt(weights @ centered**2 / (1 - weights @ weights))
    loadings = vol[:, None] * vectors
    specific_var = vol**2 * specific
    covariance = (loadings * factors) @ loadings.T + np.diag(specific_var)
    # Equal-weight market proxy, estimated on the same historical window.
    sample_cov = (x - mean).T @ (x - mean) / (len(x) - 1)
    market_weights = np.ones(x.shape[1]) / x.shape[1]
    beta = sample_cov @ market_weights / (market_weights @ sample_cov @ market_weights)
    return RiskModel(covariance, loadings, factors, specific_var, mean, beta,
                     history.index[-1], forecast_date)


def bias_statistics(realized_returns, predicted_variances):
    """Per-portfolio RMS standardized returns; target 1, >1 underestimates risk.

    realized_returns and predicted_variances have shape (dates, portfolios).
    Daily means are not removed: this is a second-moment forecast diagnostic.
    """
    realized = np.asarray(realized_returns, dtype=float)
    predicted = np.asarray(predicted_variances, dtype=float)
    if realized.shape != predicted.shape or (predicted <= 0).any():
        raise ValueError("Incompatible returns or nonpositive variances")
    return np.sqrt(np.mean(realized**2 / predicted, axis=0))
