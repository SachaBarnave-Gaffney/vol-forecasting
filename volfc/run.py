"""Run the whole study:  python -m volfc.run [--source bundled|yahoo] [--assets "S&P 500"] [--horizons 1 5 22]

Writes forecasts (results/forecasts/), score tables (results/*.csv, results/summary.md), LaTeX tables and
figures for the report (report/tables/, report/figures/)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import data as D
from . import evaluate as E
from . import report as R
from .models import all_models

RESULTS = Path("results")


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


def cache_path(source: str, name: str, prices: pd.DataFrame, horizon: int, test_start: str,
               refit_every: int) -> Path:
    """One file per data source, price range and setting, so a run never reuses another run's forecasts."""
    span = f"{prices.index[0]:%Y%m%d}-{prices.index[-1]:%Y%m%d}"
    start = f"{pd.Timestamp(test_start):%Y%m%d}"
    return RESULTS / "forecasts" / f"{source}_{slug(name)}_{span}_h{horizon}_test{start}_refit{refit_every}.csv"


def forecasts_for(source: str, name: str, prices: pd.DataFrame, horizon: int, test_start: str, refit_every: int,
                  force: bool) -> pd.DataFrame:
    path = cache_path(source, name, prices, horizon, test_start, refit_every)
    if path.exists() and not force:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    preds = E.forecast(prices, horizon, test_start, refit_every, all_models())
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path)
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="bundled", choices=["bundled", "yahoo"])
    ap.add_argument("--assets", nargs="*", help="subset of asset names")
    ap.add_argument("--horizons", nargs="*", type=int, default=[1, 5, 22])
    ap.add_argument("--test-start", default="2008-01-01")
    ap.add_argument("--refit-every", type=int, default=63, help="trading days between re-fits (63 = quarterly)")
    ap.add_argument("--force", action="store_true", help="recompute saved forecasts (and re-download Yahoo prices)")
    ap.add_argument("--forecast-only", action="store_true", help="skip the summary/report step")
    args = ap.parse_args()

    prices = D.load(args.source, refresh=args.force)
    if args.assets:
        prices = {k: v for k, v in prices.items() if k in args.assets}
    all_preds = {}
    for name, px in prices.items():
        for h in args.horizons:
            print(f"forecasting {name}, h={h} ...", flush=True)
            all_preds[(name, h)] = forecasts_for(args.source, name, px, h, args.test_start, args.refit_every,
                                                 args.force)
    if args.forecast_only:
        return
    scores = pd.concat([E.score(p, h).assign(asset=a, horizon=h) for (a, h), p in all_preds.items()])
    var = pd.concat([E.var_backtest(p).assign(asset=a) for (a, h), p in all_preds.items() if h == 1])
    pairs = pd.concat([E.compare_pairs(p, h).assign(asset=a, horizon=h) for (a, h), p in all_preds.items()])
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    var.to_csv(RESULTS / "var_backtest.csv", index=False)
    pairs.to_csv(RESULTS / "pairwise_tests.csv", index=False)
    md = R.summary_markdown(scores, var, pairs, all_preds, args.source)
    (RESULTS / "summary.md").write_text(md)
    R.write_latex_tables(scores, var, pairs, Path("report/tables"))
    R.write_figures(scores, all_preds, Path("report/figures"))
    print(md)


if __name__ == "__main__":
    main()
