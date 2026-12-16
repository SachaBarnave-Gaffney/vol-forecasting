import numpy as np
import pandas as pd
import pytest

from volfc import data, evaluate, features, run
from volfc.models import BENCHMARK, GARCH, HAR, all_models


@pytest.fixture(scope="module")
def prices():
    return data.load("bundled")["S&P 500"]


def test_bundled_data_is_clean(prices):
    assert len(prices) > 4900
    assert (prices.High >= prices[["Open", "Close"]].max(axis=1)).all()
    assert prices.index.is_monotonic_increasing


@pytest.mark.parametrize("h", [1, 5])
def test_target_is_future_average(prices, h):
    X = features.build(prices, h)
    rv = features.garman_klass(prices)
    t = X.index[100]
    pos = rv.index.get_loc(t)
    assert X.loc[t, "target"] == pytest.approx(rv.iloc[pos + 1:pos + 1 + h].mean())
    assert X.loc[t, "rv_d"] == pytest.approx(rv.iloc[pos])


def test_features_do_not_look_ahead(prices):
    """Changing prices after day t must not change any feature of day t."""
    X1 = features.build(prices, 1)
    t = X1.index[1000]
    shocked = prices.copy()
    shocked.loc[shocked.index > t, ["Open", "High", "Low", "Close"]] *= [1.2, 1.5, 0.8, 1.1]
    X2 = features.build(shocked, 1)
    pd.testing.assert_series_equal(X1.loc[t, features.ALL_FEATURES], X2.loc[t, features.ALL_FEATURES])


class _Spy(HAR):
    """HAR that records the last training day and the first forecast day of every refit."""
    def __init__(self):
        self.seen = []

    def fit(self, train, returns, horizon):
        self.last_train = train.index[-1]
        return super().fit(train, returns, horizon)

    def predict(self, test, returns, horizon):
        self.seen.append((self.last_train, test.index[0]))
        return super().predict(test, returns, horizon)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_training_targets_end_before_first_forecast_day(prices, h):
    spy = _Spy()
    evaluate.forecast(prices.loc[:"2008-12-31"], h, test_start="2008-01-01", models=[spy])
    pos = prices.index.get_indexer
    assert len(spy.seen) > 2
    for last_train, first_test in spy.seen:
        assert pos([last_train])[0] + h < pos([first_test])[0]      # last target day comes before the first test day


@pytest.mark.parametrize("h", [1, 22])
def test_garch_scale_matches_target_horizon(prices, h):
    """On the training window the scaled h-day forecasts have the same mean as the h-day target."""
    px = prices.loc[:"2007-12-31"]
    train = features.build(px, h)
    returns = features.log_returns(px.Close)
    m = GARCH().fit(train, returns, h)
    assert np.nanmean(m.predict(train, returns, h)) == pytest.approx(train.target.mean(), rel=1e-3)


def test_saved_forecasts_are_not_shared_between_runs(prices):
    base = ("bundled", "S&P 500", prices, 1, "2008-01-01", 63)
    others = [("yahoo", *base[1:]), (*base[:2], prices.iloc[:-1], *base[3:]), (*base[:3], 5, *base[4:]),
              (*base[:4], "2012-01-01", 63), (*base[:5], 21)]
    paths = {run.cache_path(*args) for args in [base, *others]}
    assert len(paths) == 6


def test_forecasts_are_positive_and_start_on_time(prices):
    small = prices.loc[:"2008-12-31"]
    preds = evaluate.forecast(small, 5, test_start="2008-06-01", refit_every=126,
                              models=[HAR()] + all_models()[:2])
    assert preds.index.min() >= pd.Timestamp("2008-06-01")
    assert {BENCHMARK, "EWMA (RiskMetrics)"} <= set(preds.columns)
    assert (preds.drop(columns=["ret_next"]) > 0).all().all()


def test_har_coefficients_are_sensible(prices):
    X = features.build(prices.loc[:"2007-12-31"], 1)
    m = HAR().fit(X, None, 1).m
    assert (m.coef_ > 0).all() and 0.7 < m.coef_.sum() < 1.1     # persistence close to one


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(1)
    base = rng.gamma(2, 1, 2000)
    stat, p = evaluate.diebold_mariano(base * 0.8, base, 1)
    assert stat < 0 and p < 0.01
    stat, p = evaluate.diebold_mariano(base, base + rng.normal(0, 0.01, 2000), 1)
    assert p > 0.05


def test_kupiec():
    hits = np.zeros(1000, dtype=bool)
    hits[:10] = True
    assert evaluate.kupiec(hits, 0.01) == pytest.approx(1.0)
    hits[:40] = True
    assert evaluate.kupiec(hits, 0.01) < 0.001


def test_christoffersen_flags_clusters():
    spread = np.zeros(1000, dtype=bool)
    spread[::100] = True
    cluster = np.zeros(1000, dtype=bool)
    cluster[500:510] = True
    assert evaluate.christoffersen(spread) > 0.5
    assert evaluate.christoffersen(cluster) < 0.001
