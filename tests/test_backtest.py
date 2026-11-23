import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from numpy.testing import assert_allclose
from qr.backtest import rank_weights, make_features, evaluate, combine_forecasts


def test_rank_against_scipy_and_ties():
    a = np.array([1., 1., 5., -2., 7.])
    ranks = rankdata(a)
    expected = ranks-ranks.mean()
    expected /= abs(expected).sum()
    assert_allclose(rank_weights(a), expected)
    assert_allclose(rank_weights(np.ones(5)), 0)


def test_accounting_with_drift_and_liquidation():
    r = np.array([[.1, -.1], [.02, .03]])
    w = np.array([[.5,-.5],[.5,-.5]])
    _, path = evaluate(r,w,cost_bps=10)
    previous = w[0]*(1+r[0])/(1+.1-.001)
    trade2 = abs(w[1]-previous).sum()
    closing_notional = abs(w[1]*(1+r[1])).sum()
    assert_allclose(path.turnover, [1, trade2+closing_notional])
    assert_allclose(path.net_return, [.099, -.005-.001*(trade2+closing_notional)])
    assert_allclose(path.wealth, pd.Series(1+path.net_return).cumprod())


def test_causality_of_features_and_combinations():
    rng = np.random.default_rng(20)
    r = pd.DataFrame(rng.normal(0,.01,(900,10)),index=pd.bdate_range("2012-01-02",periods=900))
    cut = 750
    changed = r.copy()
    changed.iloc[cut:] *= -50
    a, b = make_features(r), make_features(changed)
    assert_allclose(a[:cut+2],b[:cut+2],equal_nan=True)
    pa, audit = combine_forecasts(r,a,start="2014-01-01")
    pb, _ = combine_forecasts(changed,b,start="2014-01-01")
    for name in pa:
        date = r.index[cut]
        assert_allclose(pa[name].loc[:date],pb[name].loc[:date])
    assert (pd.to_datetime(audit.training_end) < pd.to_datetime(audit.prediction_start)).all()


def test_walk_forward_ridge_matches_sklearn():
    rng = np.random.default_rng(9)
    r = pd.DataFrame(rng.normal(0,.01,(800,10)),index=pd.bdate_range("2012-01-02",periods=800))
    features = make_features(r)
    predictions, audit = combine_forecasts(r,features,start="2014-01-01")
    date = predictions["ridge"].index[0]
    t = r.index.get_loc(date)
    x = features[t-253:t-1].reshape(-1,10)
    target = r.iloc[t-253:t-1].to_numpy()
    target -= target.mean(axis=1,keepdims=True)
    # NumPy module minimizes mean squared loss + .1 ||coef||².
    reference = Ridge(alpha=.1*len(x),fit_intercept=False,solver="cholesky").fit(x,target.ravel())
    assert_allclose(predictions["ridge"].loc[date],reference.predict(features[t]),atol=1e-14)
