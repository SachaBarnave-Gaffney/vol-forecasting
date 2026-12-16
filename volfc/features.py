"""Build the forecasting dataset. Every feature for day t uses only information known at the close of day t;
the target is the average variance over the NEXT h trading days."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .measures import TRADING_DAYS, garman_klass, log_returns

# HAR (Corsi 2009): yesterday, last week, last month of realised variance.
HAR_FEATURES = ["rv_d", "rv_w", "rv_m"]
# Extra information on top of HAR.
EXTRA_FEATURES = ["rv_q", "ret_d", "abs_ret_d", "neg_ret_d", "ret_w", "neg_ret_w", "range_d", "gap_d"]
ALL_FEATURES = HAR_FEATURES + EXTRA_FEATURES
# The extra inputs split into groups, for the ablation.
RETURN_FEATURES = ["ret_d", "neg_ret_d", "ret_w", "neg_ret_w"]
RANGE_FEATURES = ["range_d", "abs_ret_d", "gap_d"]
NO_GAP_FEATURES = [f for f in ALL_FEATURES if f != "gap_d"]
VIX_FEATURES = ALL_FEATURES + ["vix_var"]


def build(df: pd.DataFrame, horizon: int, measure: Callable = garman_klass,
          vix: pd.Series | None = None) -> pd.DataFrame:
    """Features and target. `measure` is the daily variance estimator; `vix` (closing level, optional) adds the
    implied daily variance (VIX/100)^2 / 252."""
    rv = measure(df)
    r = log_returns(df.Close)
    out = pd.DataFrame(index=df.index)
    out["rv_d"] = rv
    out["rv_w"] = rv.rolling(5).mean()
    out["rv_m"] = rv.rolling(22).mean()
    out["rv_q"] = rv.rolling(66).mean()
    out["ret_d"] = r
    out["abs_ret_d"] = r.abs()
    out["neg_ret_d"] = r.clip(upper=0)                       # leverage effect: falls raise future vol
    out["ret_w"] = r.rolling(5).sum()
    out["neg_ret_w"] = out.ret_w.clip(upper=0)
    out["range_d"] = np.log(df.High / df.Low)
    out["gap_d"] = np.log(df.Open / df.Close.shift(1))      # overnight move
    out["ret_next"] = r.shift(-1)                            # next-day return, for the VaR backtest only
    if vix is not None:
        out["vix_var"] = (vix.reindex(df.index).ffill(limit=5) / 100) ** 2 / TRADING_DAYS
    # Target: mean daily variance over days t+1 .. t+h.
    out["target"] = rv[::-1].rolling(horizon).mean()[::-1].shift(-1)
    return out.dropna(subset=ALL_FEATURES + ["target"] + (["vix_var"] if vix is not None else []))
