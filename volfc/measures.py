"""Volatility measures and loss functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass (1980) daily variance from open, high, low, close.

    sigma^2 = 0.5 * ln(H/L)^2 - (2 ln 2 - 1) * ln(C/O)^2
    About 7x more efficient than squared close-to-close returns as a proxy of the true daily variance.
    """
    hl = np.log(df.High / df.Low)
    co = np.log(df.Close / df.Open)
    var = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    return var.clip(lower=1e-10).rename("gk")


def parkinson(df: pd.DataFrame) -> pd.Series:
    """Parkinson (1980) daily variance from the high-low range only."""
    return (np.log(df.High / df.Low) ** 2 / (4 * np.log(2))).rename("parkinson")


def annualised_vol(variance) -> np.ndarray:
    """Daily variance -> annualised volatility in %."""
    return 100 * np.sqrt(np.asarray(variance) * TRADING_DAYS)


def mse(y, f) -> np.ndarray:
    return (np.asarray(y) - np.asarray(f)) ** 2


def qlike(y, f) -> np.ndarray:
    """QLIKE loss  y/f - ln(y/f) - 1  (Patton 2011): robust to noise in the volatility proxy,
    and penalises under-prediction of risk more than over-prediction. Zero when f == y."""
    r = np.asarray(y) / np.asarray(f)
    return r - np.log(r) - 1
