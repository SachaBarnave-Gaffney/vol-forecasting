import numpy as np
import pandas as pd
import pytest

from volfc import data, evaluate, features
from volfc.models import BENCHMARK, HAR, all_models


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
    shocked.loc[shocked.index > t, ["High"]] *= 1.5
    X2 = features.build(shocked, 1)
    pd.testing.assert_series_equal(X1.loc[t, features.ALL_FEATURES], X2.loc[t, features.ALL_FEATURES])


def test_forecast_has_no_training_overlap_and_all_models(prices):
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
