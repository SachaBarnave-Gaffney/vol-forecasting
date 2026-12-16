"""Expanding-window out-of-sample evaluation, Diebold-Mariano tests, the Model Confidence Set and a backtest of
99% Value-at-Risk and Expected Shortfall."""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from . import features as F
from .measures import garman_klass, log_returns, mse, qlike
from .models import BENCHMARK, all_models


def forecast(prices: pd.DataFrame, horizon: int, test_start: str = "2008-01-01", refit_every: int = 63,
             models=None, test_end: str | None = None, measure=garman_klass, vix=None) -> pd.DataFrame:
    """Out-of-sample forecasts for every day from `test_start` (to the day before `test_end`). Models are
    re-fitted every `refit_every` days on all data whose target window has fully ended (no look-ahead), then frozen
    until the next refit."""
    models = models or all_models()
    data = F.build(prices, horizon, measure, vix)
    rv = measure(prices)
    data["_rv_252"] = rv.rolling(252).mean().reindex(data.index)
    data["_ewma"] = rv.ewm(alpha=0.06, adjust=False).mean().reindex(data.index)
    data = data.dropna(subset=["_rv_252"])
    returns = log_returns(prices.Close)
    test_idx = np.flatnonzero(data.index >= pd.Timestamp(test_start))
    stop = len(data) if test_end is None else int((data.index < pd.Timestamp(test_end)).sum())
    if len(test_idx) == 0:
        raise ValueError("No test days after test_start")
    out = []
    for block_start in range(test_idx[0], stop, refit_every):
        block = data.iloc[block_start:min(block_start + refit_every, stop)]
        # Training rows: their target (days t+1..t+h) must end before the first test day.
        train = data.iloc[:max(block_start - horizon, 0)]
        preds = {"target": block.target.to_numpy(), "ret_next": block.ret_next.to_numpy()}
        for mdl in models:
            preds[mdl.name] = mdl.fit(train, returns, horizon).predict(block, returns, horizon)
        out.append(pd.DataFrame(preds, index=block.index))
    return pd.concat(out)


def newey_west_var(d: np.ndarray, lag: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int = 1) -> tuple[float, float]:
    """DM test of equal predictive accuracy; negative statistic = model a has lower loss than b."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    lag = max(horizon - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    stat = d.mean() / np.sqrt(newey_west_var(d, lag) / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def score(preds: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Average MSE and QLIKE per model, ratio to the HAR benchmark, and DM tests against HAR."""
    y = preds.target.to_numpy()
    models = [c for c in preds.columns if c not in ("target", "ret_next")]
    bench_q, bench_m = qlike(y, preds[BENCHMARK]), mse(y, preds[BENCHMARK])
    rows = []
    for name in models:
        f = np.maximum(preds[name].to_numpy(), 1e-10)
        lq, lm = qlike(y, f), mse(y, f)
        dm_q, p_q = (np.nan, np.nan) if name == BENCHMARK else diebold_mariano(lq, bench_q, horizon)
        dm_m, p_m = (np.nan, np.nan) if name == BENCHMARK else diebold_mariano(lm, bench_m, horizon)
        rows.append({"model": name, "qlike": lq.mean(), "mse": lm.mean(),
                     "qlike_vs_har": lq.mean() / bench_q.mean(), "mse_vs_har": lm.mean() / bench_m.mean(),
                     "dm_qlike": dm_q, "p_qlike": p_q, "dm_mse": dm_m, "p_mse": p_m})
    return pd.DataFrame(rows)


# Direct tests of the two questions: (model a, model b), negative DM = a is better.
PAIRS = [("Random forest (HAR inputs)", "HAR (log)"),
         ("Gradient boosting (HAR inputs)", "HAR (log)"),
         ("HAR + extra inputs (linear)", "HAR (log)"),
         ("Gradient boosting (all inputs)", "HAR + extra inputs (linear)")]


def compare_pairs(preds: pd.DataFrame, horizon: int, pairs=None) -> pd.DataFrame:
    """Diebold-Mariano tests (QLIKE) between models that differ only in flexibility or only in information."""
    rows = []
    for a, b in pairs or PAIRS:
        la, lb = qlike(preds.target, preds[a]), qlike(preds.target, preds[b])
        dm, p = diebold_mariano(la, lb, horizon)
        rows.append({"model": a, "against": b, "qlike_ratio": la.mean() / lb.mean(), "dm": dm, "p": p})
    return pd.DataFrame(rows)


def confidence_set(preds: pd.DataFrame, horizon: int, reps: int = 5000) -> pd.Series:
    """Model Confidence Set (Hansen, Lunde and Nason 2011) on QLIKE: p-value per model. Models with p >= 0.10 form
    the 90% set, which contains the best model with 90% probability. Stationary bootstrap, mean block of
    max(22, 2h) days."""
    models = [c for c in preds.columns if c not in ("target", "ret_next")]
    losses = pd.DataFrame({m: qlike(preds.target, preds[m]) for m in models})
    mcs = MCS(losses, size=0.10, reps=reps, block_size=max(22, 2 * horizon), seed=0)
    mcs.compute()
    return mcs.pvalues["Pvalue"].reindex(models).rename("mcs_p")


# --- Value-at-Risk backtest --------------------------------------------------------------------
def kupiec(hits: np.ndarray, p: float) -> float:
    """Kupiec (1995) proportion-of-failures test: p-value that the hit rate equals p."""
    n, x = len(hits), int(hits.sum())
    if x in (0, n):
        ll_alt = 0.0
    else:
        pi = x / n
        ll_alt = (n - x) * np.log(1 - pi) + x * np.log(pi)
    ll_null = (n - x) * np.log(1 - p) + x * np.log(p)
    return float(stats.chi2.sf(-2 * (ll_null - ll_alt), 1))


def christoffersen(hits: np.ndarray) -> float:
    """Christoffersen (1998) independence test: p-value that hits do not cluster."""
    h = hits.astype(int)
    n00 = ((h[:-1] == 0) & (h[1:] == 0)).sum()
    n01 = ((h[:-1] == 0) & (h[1:] == 1)).sum()
    n10 = ((h[:-1] == 1) & (h[1:] == 0)).sum()
    n11 = ((h[:-1] == 1) & (h[1:] == 1)).sum()
    if n01 + n11 == 0:
        return 1.0

    def safe_ll(n_0, n_1, pi):
        out = 0.0
        if n_0:
            out += n_0 * np.log(1 - pi)
        if n_1:
            out += n_1 * np.log(pi)
        return out

    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_alt = safe_ll(n00, n01, pi0) + safe_ll(n10, n11, pi1)
    ll_null = safe_ll(n00 + n10, n01 + n11, pi)
    return float(stats.chi2.sf(-2 * (ll_null - ll_alt), 1))


def dynamic_quantile(hits: np.ndarray, var: np.ndarray, p: float, lags: int = 4, sims: int = 2000) -> float:
    """Engle and Manganelli (2004) dynamic quantile test: p-value that breaches cannot be predicted from a constant,
    the last `lags` breaches and today's VaR. With a 1% VaR breaches are rare and the chi-square limit is poor, so
    the p-value is simulated with independent breaches of probability p (VaR path held fixed)."""
    v = (var - var.mean()) / var.std()

    def stat(h):
        h = h.astype(float) - p
        X = np.column_stack([np.ones(len(h) - lags), *(h[lags - k:-k] for k in range(1, lags + 1)), v[lags:]])
        xy = X.T @ h[lags:]
        return xy @ np.linalg.pinv(X.T @ X) @ xy / (p * (1 - p))

    rng = np.random.default_rng(0)
    null = np.array([stat(rng.random(len(hits)) < p) for _ in range(sims)])
    return float((1 + (null >= stat(hits)).sum()) / (1 + sims))


def shortfall_test(excess: np.ndarray, reps: int = 10000) -> float:
    """McNeil and Frey (2000): on breach days, (return - ES) / volatility should average zero. One-sided bootstrap
    p-value against losses being worse than the Expected Shortfall."""
    n = len(excess)
    if n < 2 or excess.std() == 0:
        return float("nan")

    def t(x):
        sd = x.std(axis=-1, ddof=1)
        return x.mean(axis=-1) / np.where(sd > 0, sd, np.inf) * np.sqrt(n)

    centred = excess - excess.mean()
    draws = centred[np.random.default_rng(0).integers(0, n, (reps, n))]
    return float((1 + (t(draws) <= t(excess)).sum()) / (1 + reps))


def tail_paths(r: np.ndarray, f: np.ndarray, first: int, alpha: float) -> tuple[np.ndarray, ...]:
    """Volatility of returns implied by the variance forecasts `f`, and the empirical `alpha` quantile and tail mean
    of past standardised returns from day `first` on. Values for day i use returns before day i only."""
    scale = (pd.Series(r**2).expanding().mean().shift(1) / pd.Series(f).expanding().mean().shift(1)).to_numpy()
    sd = np.sqrt(f * scale)
    std = r / sd
    q, es = np.full(len(r), np.nan), np.full(len(r), np.nan)
    for i in range(first, len(r)):
        past = std[1:i]                                      # the first day has no scale yet
        q[i] = np.quantile(past, alpha)
        es[i] = past[past <= q[i]].mean()
    return sd, q, es


def var_backtest(preds: pd.DataFrame, start: str, alpha: float = 0.01) -> pd.DataFrame:
    """1-day 99% VaR and Expected Shortfall from each model's variance forecast, tested from `start`.

    The forecast (on the Garman-Klass scale) is mapped to return variance with a scale factor, and the tail of
    standardised returns is taken either from the normal distribution or from the empirical distribution of past
    standardised returns (filtered historical simulation). The scale and the tail use only returns observed
    before each day (expanding window); `preds` must therefore begin well before `start`."""
    r = preds.ret_next.to_numpy()
    ok = preds.index >= pd.Timestamp(start)
    if (~ok).sum() < 250:
        raise ValueError("Need at least 250 forecasts before `start` to initialise the scale and the quantile")
    models = [c for c in preds.columns if c not in ("target", "ret_next")]
    z = stats.norm.ppf(alpha)
    rows = []
    for name in models:
        f = np.maximum(preds[name].to_numpy(), 1e-10)
        sd, q_emp, es_emp = tail_paths(r, f, int((~ok).sum()), alpha)
        std = r / sd
        for method, q, es in (("Normal", np.full(len(r), z), np.full(len(r), -stats.norm.pdf(z) / alpha)),
                              ("Filtered historical", q_emp, es_emp)):
            hits = (std < q)[ok]
            excess = (std - es)[ok][hits]
            rows.append({"model": name, "method": method, "days": int(ok.sum()), "breaches": int(hits.sum()),
                         "breach_rate": hits.mean(), "kupiec_p": kupiec(hits, alpha),
                         "consecutive": int((hits[1:] & hits[:-1]).sum()), "independence_p": christoffersen(hits),
                         "dq_p": dynamic_quantile(hits, (q * sd)[ok], alpha), "es_p": shortfall_test(excess)})
    return pd.DataFrame(rows)
