import numpy as np
import pandas as pd
import pytest

from volfc import measures as M


def test_garman_klass_formula():
    df = pd.DataFrame({"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0]})
    hl, co = np.log(102 / 99), np.log(101 / 100)
    assert M.garman_klass(df).iloc[0] == pytest.approx(0.5 * hl**2 - (2 * np.log(2) - 1) * co**2)


def test_garman_klass_unbiased_on_simulated_brownian_motion():
    rng = np.random.default_rng(0)
    sigma, n_days, steps = 0.01, 2000, 2000
    paths = np.cumsum(rng.normal(0, sigma / np.sqrt(steps), (n_days, steps)), axis=1)
    o = np.zeros(n_days)
    df = pd.DataFrame({"Open": np.exp(o), "High": np.exp(np.maximum(paths.max(1), 0)),
                       "Low": np.exp(np.minimum(paths.min(1), 0)), "Close": np.exp(paths[:, -1])})
    # Discrete sampling slightly understates the true high-low range, so allow a small downward bias.
    assert M.garman_klass(df).mean() == pytest.approx(sigma**2, rel=0.06)


def test_qlike_is_zero_at_truth_and_asymmetric():
    assert M.qlike([2.0], [2.0])[0] == pytest.approx(0)
    # Under-predicting risk by 2x costs more than over-predicting by 2x.
    assert M.qlike([2.0], [1.0])[0] > M.qlike([2.0], [4.0])[0]


def test_annualised_vol():
    assert M.annualised_vol(0.01**2) == pytest.approx(100 * 0.01 * np.sqrt(252))
