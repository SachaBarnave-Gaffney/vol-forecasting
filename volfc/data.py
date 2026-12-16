"""Load daily OHLC prices.

Two sources:
  - "bundled": real S&P 500 and NASDAQ Composite daily OHLC, 1999-2018, shipped with the `arch` package.
    Works offline, so results are reproducible by anyone.
  - "yahoo":   any tickers from Yahoo Finance via `yfinance` (needs internet), cached in data/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
YAHOO_DEFAULT = {
    "S&P 500": "^GSPC",
    "NASDAQ Composite": "^IXIC",
    "Euro Stoxx 50": "^STOXX50E",
    "SMI": "^SSMI",
    "FTSE 100": "^FTSE",
    "Nikkei 225": "^N225",
}
COLUMNS = ["Open", "High", "Low", "Close"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[COLUMNS].astype(float).dropna()
    df = df[(df > 0).all(axis=1)]
    # Drop rows that violate Low <= Open, Close <= High (bad prints).
    ok = (df.Low <= df[["Open", "Close"]].min(axis=1)) & (df.High >= df[["Open", "Close"]].max(axis=1))
    df = df[ok & (df.High > df.Low)]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df.sort_index()


def load_bundled() -> dict[str, pd.DataFrame]:
    from arch.data import nasdaq, sp500
    return {"S&P 500": _clean(sp500.load()), "NASDAQ Composite": _clean(nasdaq.load())}


def load_yahoo(tickers: dict[str, str] | None = None, start: str = "2000-01-01",
               refresh: bool = False) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    tickers = tickers or YAHOO_DEFAULT
    DATA_DIR.mkdir(exist_ok=True)
    out = {}
    for name, ticker in tickers.items():
        cache = DATA_DIR / f"{ticker.strip('^').replace('=', '_')}_from{start}.csv"
        if cache.exists() and not refresh:
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
        else:
            df = yf.download(ticker, start=start, auto_adjust=False, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty:
                raise RuntimeError(f"No data for {ticker} (check your internet connection)")
            df.to_csv(cache)
        out[name] = _clean(df)
    return out


def load(source: str = "bundled", refresh: bool = False) -> dict[str, pd.DataFrame]:
    if source == "bundled":
        return load_bundled()
    if source == "yahoo":
        return load_yahoo(refresh=refresh)
    raise ValueError(f"Unknown source {source!r} (use 'bundled' or 'yahoo')")
