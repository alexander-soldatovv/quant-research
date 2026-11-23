"""S07 dependencies: causal alphas, three past-only combinations and accounting."""
import numpy as np
import pandas as pd


HORIZONS = (1, 2, 3, 5, 10, 20, 40, 60, 120, 240)


def make_features(returns):
    """Ten return-only rank alphas with a full trading-day execution lag.

    Feature on return date t uses data no later than t-2. Short reversal for
    horizons <=5; momentum otherwise. Ranks are cross-sectional, never temporal.
    """
    arrays = []
    for h in HORIZONS:
        raw = returns.rolling(h).sum().shift(2)
        if h <= 5:
            raw = -raw
        ranks = raw.rank(axis=1, method="average", pct=True)
        ranks = ranks.sub(ranks.mean(axis=1), axis=0)
        ranks = ranks.div(ranks.std(axis=1, ddof=0), axis=0)
        arrays.append(ranks.to_numpy())
    return np.stack(arrays, axis=-1)


def combine_forecasts(returns, features, *, start="2015-01-01", ridge=0.1):
    """Monthly refit on previous 252 completed days; no OOS model selection.

    IC is rolling mean cross-sectional rank/Pearson correlation (features are
    ranks). Equal and IC combinations are calibrated to daily return units by
    a pooled slope on the training year. Ridge uses NumPy normal equations.
    Training stops at t-2 to allow execution and all training labels to mature.
    """
    r = returns.to_numpy()
    y = r - r.mean(axis=1, keepdims=True)
    predictions = {name: np.full_like(r, np.nan) for name in ("equal", "ic", "ridge")}
    audit = []
    months = returns.index.to_period("M")
    for month in months.unique():
        test = np.flatnonzero(months == month)
        t = test[0]
        if returns.index[t] < pd.Timestamp(start) or t < 494:
            continue
        train = np.arange(t-253, t-1)
        xtrain = features[train]
        if not np.isfinite(xtrain).all():
            continue
        target = y[train]
        ic = np.mean(np.mean(xtrain * target[:, :, None], axis=1)
                     / np.maximum(target.std(axis=1), 1e-12)[:, None], axis=0)
        coef = ic / max(abs(ic).sum(), 1e-12)
        equal = np.ones(features.shape[-1]) / features.shape[-1]
        for name, c in (("equal", equal), ("ic", coef)):
            score = xtrain @ c
            slope = np.sum(score * target) / np.sum(score**2)
            predictions[name][test] = (features[test] @ c) * slope
        flat = xtrain.reshape(-1, xtrain.shape[-1])
        target_flat = target.ravel()
        gram = flat.T @ flat / len(flat)
        c = np.linalg.solve(gram + ridge * np.eye(flat.shape[1]), flat.T @ target_flat / len(flat))
        predictions["ridge"][test] = features[test] @ c
        audit.append(dict(prediction_start=str(returns.index[t].date()),
                          training_end=str(returns.index[train[-1]].date()),
                          training_days=len(train)))
    valid = np.isfinite(predictions["ridge"]).all(axis=1)
    return {name: pd.DataFrame(pred[valid], index=returns.index[valid], columns=returns.columns)
            for name, pred in predictions.items()}, pd.DataFrame(audit)


def rank_weights(alpha):
    ranks = pd.Series(np.asarray(alpha)).rank(method="average").to_numpy()
    ranks -= ranks.mean()
    gross = abs(ranks).sum()
    return ranks / gross if gross else np.zeros_like(ranks)


def drift_weights(weights, realized_returns, cost=0.0):
    """Next pre-trade weights, including short positions and change in NAV."""
    net_return = weights @ realized_returns - cost
    if net_return <= -1:
        raise ValueError("Portfolio exhausted NAV")
    return weights * (1 + realized_returns) / (1 + net_return)


def evaluate(returns, weights, *, cost_bps=10):
    """Trade -> charge cost on full L1 traded notional -> earn daily return.

    Includes initial entry and terminal liquidation. Cash financing and borrow
    fees are excluded explicitly; cost_bps is one-way cost, not half-turnover.
    """
    r, w = np.asarray(returns), np.asarray(weights)
    if r.shape != w.shape or not np.isfinite(r).all() or not np.isfinite(w).all():
        raise ValueError("Invalid weights/returns")
    previous = np.zeros(w.shape[1])
    gross, costs, turnover = [], [], []
    rate = cost_bps / 10000
    for rt, wt in zip(r, w):
        traded = abs(wt - previous).sum()
        fee = rate * traded
        gross.append(wt @ rt)
        costs.append(fee)
        turnover.append(traded)
        previous = drift_weights(wt, rt, fee)
    # Express terminal trade in the LAST day's opening NAV units, like its P&L.
    liquidation_notional = abs(w[-1] * (1 + r[-1])).sum()
    turnover[-1] += liquidation_notional
    costs[-1] += rate * liquidation_notional
    gross, costs, turnover = map(np.asarray, (gross, costs, turnover))
    net = gross - costs
    wealth = np.r_[1.0, np.cumprod(1 + net)]
    std = net.std(ddof=1)
    metrics = dict(sharpe=np.sqrt(252) * net.mean() / std if std else 0.,
                   annual_return=wealth[-1] ** (252 / len(net)) - 1,
                   annual_volatility=std * np.sqrt(252),
                   average_daily_turnover=turnover.mean(),
                   max_drawdown=np.min(wealth / np.maximum.accumulate(wealth) - 1),
                   mean_gross_exposure=abs(w).sum(axis=1).mean(),
                   annual_cost=costs.mean() * 252)
    return metrics, pd.DataFrame(dict(gross_return=gross, cost=costs, net_return=net,
                                      turnover=turnover, wealth=wealth[1:]))
