"""Frozen sprint-14 data, strategy definitions and causal weight paths."""
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

from qr.backtest import make_features, rank_weights, drift_weights, evaluate

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/30_Industry_Portfolios_Daily_CSV.zip"
SHA256 = "baf937f37987aef19b8e86b550337e435d565646fe57c28b76f459c1266d7d2e"
START = "2013-01-01"
DEV_END = "2023-12-31"
HOLDOUT_START = "2024-01-01"
HOLDOUT_END = "2024-12-31"
COST_BPS = 10


def load_panel(root, end=DEV_END):
    """Only return the requested interval; development never receives 2024."""
    if end not in (DEV_END, HOLDOUT_END):
        raise ValueError("Unregistered data boundary")
    raw = Path(root) / "data/raw/french_30_202412.zip"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        payload = urlopen(URL, timeout=120).read()
        if sha256(payload).hexdigest() != SHA256:
            raise ValueError("Archive hash mismatch")
        raw.write_bytes(payload)
    if sha256(raw.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Archive hash mismatch")
    with ZipFile(raw) as z:
        lines = z.read("30_Industry_Portfolios_Daily.csv").decode("utf-8-sig").splitlines()
    first = next(i for i, line in enumerate(lines) if re.match(r"^\d{8},", line))
    selected = []
    for line in lines[first:]:
        if not re.match(r"^\d{8},", line):
            break
        date = line[:8]
        if "20100101" <= date <= end.replace("-", ""):
            selected.append(line)
    frame = pd.read_csv(StringIO("\n".join([lines[first - 1], *selected])), index_col=0)
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m%d")
    frame.columns = frame.columns.str.strip()
    frame = frame.replace([-99.99, -999], np.nan) / 100
    if frame.shape[1] != 30 or frame.isna().any().any() or not frame.index.is_unique:
        raise ValueError("Expected complete 30-industry panel; do not silently impute")
    return frame


def variants():
    configs = []
    for k, window, entry, exit_ in product((2, 4), (40, 60), (1.0, 1.5), (.25, .5)):
        configs.append(dict(id=f"AL_k{k}_w{window}_e{entry:g}_x{exit_:g}", family="AL",
                            factors=k, ou_window=window, entry=entry, exit=exit_))
    for ridge, train, rebalance in product((.01, .1, 1., 10.), (252, 504), (5, 21)):
        configs.append(dict(id=f"ML_l{ridge:g}_t{train}_r{rebalance}", family="ML",
                            ridge=ridge, train=train, rebalance=rebalance))
    return configs


def pca_loadings(history, factors):
    r = np.asarray(history, dtype=float)
    vol = r.std(axis=0, ddof=1)
    z = (r - r.mean(axis=0)) / vol
    values, vectors = np.linalg.eigh(z.T @ z / (len(r) - 1))
    v = vectors[:, np.argsort(values)[-factors:][::-1]]
    return vol, v


def ou_scores(residual_returns, max_tau=30):
    """OLS AR(1) on cumulative residuals, equilibrium s-score in daily units."""
    x = np.vstack([np.zeros(residual_returns.shape[1]), np.cumsum(residual_returns, axis=0)])
    lag, current = x[:-1], x[1:]
    lm, cm = lag.mean(axis=0), current.mean(axis=0)
    centered = lag - lm
    denominator = (centered**2).sum(axis=0)
    b = np.divide((centered * (current - cm)).sum(axis=0), denominator,
                  out=np.zeros_like(denominator), where=denominator > 1e-20)
    a = cm - b * lm
    error = current - a - b * lag
    variance = (error**2).sum(axis=0) / (len(lag) - 2)
    valid = (b > 0) & (b < np.exp(-1 / max_tau)) & (variance > 1e-20)
    scores = np.full(len(b), np.nan)
    equilibrium = a[valid] / (1 - b[valid])
    sigma = np.sqrt(variance[valid] / (1 - b[valid]**2))
    scores[valid] = (x[-1, valid] - equilibrium) / sigma
    return scores


def neutral_weights(raw, loadings=None, limit=.1):
    w = np.asarray(raw, dtype=float).copy()
    constraints = np.ones((1, len(w)))
    if loadings is not None:
        constraints = np.vstack([constraints, np.asarray(loadings).T])
    w -= constraints.T @ np.linalg.lstsq(constraints @ constraints.T, constraints @ w, rcond=None)[0]
    gross = abs(w).sum()
    if gross > 1e-12:
        w /= gross
        w *= min(1., limit / abs(w).max())
    return w


def al_targets(returns, configs):
    r = returns.to_numpy()
    indices = np.flatnonzero(returns.index >= pd.Timestamp(START))
    result = {c["id"]: np.zeros((len(indices), r.shape[1])) for c in configs}
    states = {c["id"]: np.zeros(r.shape[1]) for c in configs}
    audit = []
    previous_month = None
    pcas = {}
    for j, t in enumerate(indices):
        month = returns.index[t].to_period("M")
        if month != previous_month:
            fit_end = t - 2
            for k in sorted({c["factors"] for c in configs}):
                pcas[k] = pca_loadings(r[t - 253:t - 1], k)
            previous_month = month
        scores = {}
        for k, window in sorted({(c["factors"], c["ou_window"]) for c in configs}):
            vol, v = pcas[k]
            history = r[t - 1 - window:t - 1]  # Last observed return is t-2.
            standardized = history / vol
            residual = (standardized - standardized @ v @ v.T) * vol
            scores[k, window] = ou_scores(residual)
        for c in configs:
            s = scores[c["factors"], c["ou_window"]]
            state = states[c["id"]]
            state[~np.isfinite(s)] = 0
            state[(state > 0) & (s >= -c["exit"])] = 0
            state[(state < 0) & (s <= c["exit"])] = 0
            state[s < -c["entry"]] = 1
            state[s > c["entry"]] = -1
            vol, v = pcas[c["factors"]]
            result[c["id"]][j] = neutral_weights(state, vol[:, None] * v)
        audit.append(dict(date=str(returns.index[t].date()), family="AL",
                          latest_signal_return=str(returns.index[t - 2].date()),
                          pca_fitted_through=str(returns.index[fit_end].date())))
    return result, pd.DataFrame(audit)


def ridge_coefficients(x, y, penalty):
    flat = np.asarray(x).reshape(-1, x.shape[-1])
    return np.linalg.solve(flat.T @ flat / len(flat) + penalty * np.eye(flat.shape[1]),
                           flat.T @ np.asarray(y).ravel() / len(flat))


def ml_targets(returns, configs, reset_date=None):
    r = returns.to_numpy()
    features = make_features(returns)
    y = r - r.mean(axis=1, keepdims=True)
    indices = np.flatnonzero(returns.index >= pd.Timestamp(START))
    predictions = {}
    audit = []
    months = returns.index.to_period("M")
    for penalty, window in sorted({(c["ridge"], c["train"]) for c in configs}):
        pred = np.zeros((len(indices), r.shape[1]))
        coef = None
        previous_month = None
        for j, t in enumerate(indices):
            month = months[t]
            if month != previous_month:
                train = np.arange(t - window - 1, t - 1)
                if not np.isfinite(features[train]).all():
                    raise ValueError("Insufficient training warmup")
                coef = ridge_coefficients(features[train], y[train], penalty)
                audit.append(dict(date=str(returns.index[t].date()), family="ML",
                                  penalty=penalty, train_days=window,
                                  training_end=str(returns.index[t - 2].date())))
                previous_month = month
            pred[j] = features[t] @ coef
        predictions[penalty, window] = pred
    result = {}
    for c in configs:
        pred = predictions[c["ridge"], c["train"]]
        w = np.zeros_like(pred)
        previous = np.zeros(r.shape[1])
        for j, t in enumerate(indices):
            if reset_date is not None and returns.index[t] >= pd.Timestamp(reset_date) and (j == 0 or returns.index[indices[j - 1]] < pd.Timestamp(reset_date)):
                previous = np.zeros(r.shape[1])
            target = neutral_weights(rank_weights(pred[j])) if j % c["rebalance"] == 0 else previous
            w[j] = target
            cost = COST_BPS / 10000 * abs(target - previous).sum()
            previous = drift_weights(target, r[t], cost)
        result[c["id"]] = w
    return result, pd.DataFrame(audit)


def run_variants(returns, configs, reset_date=None):
    al = [c for c in configs if c["family"] == "AL"]
    ml = [c for c in configs if c["family"] == "ML"]
    paths, audits = {}, []
    if al:
        targets, audit = al_targets(returns, al)
        paths.update(targets)
        audits.append(audit)
    if ml:
        targets, audit = ml_targets(returns, ml, reset_date=reset_date)
        paths.update(targets)
        audits.append(audit)
    dates = returns.index[returns.index >= pd.Timestamp(START)]
    return dates, paths, pd.concat(audits, ignore_index=True)
