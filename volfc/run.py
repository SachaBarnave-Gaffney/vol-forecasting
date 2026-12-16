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
WARMUP_YEARS = 4


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


def cache_path(source: str, name: str, prices: pd.DataFrame, horizon: int, test_start: str,
               refit_every: int, tag: str = "") -> Path:
    """One file per data source, price range, setting and (optional) `tag` for the set of models,
    so a run never reuses another run's forecasts."""
    span = f"{prices.index[0]:%Y%m%d}-{prices.index[-1]:%Y%m%d}"
    start = f"{pd.Timestamp(test_start):%Y%m%d}"
    return RESULTS / "forecasts" / f"{source}_{slug(name)}_{span}_h{horizon}_test{start}_refit{refit_every}{tag}.csv"


def forecasts_for(source: str, name: str, prices: pd.DataFrame, horizon: int, test_start: str, refit_every: int,
                  force: bool, tag: str = "", models=None, **kwargs) -> pd.DataFrame:
    """Saved forecasts if they exist, otherwise computed. `kwargs` go to evaluate.forecast; give a distinct `tag`."""
    path = cache_path(source, name, prices, horizon, test_start, refit_every, tag)
    if path.exists() and not force:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    preds = E.forecast(prices, horizon, test_start, refit_every, models or all_models(), **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path)
    return preds


def var_forecasts(source, name, prices, test_start, refit_every, force, preds) -> pd.DataFrame:
    """One-day forecasts preceded by WARMUP_YEARS of earlier out-of-sample forecasts, which initialise the VaR scale
    and quantile so that the backtest covers the whole test period."""
    early = (pd.Timestamp(test_start) - pd.DateOffset(years=WARMUP_YEARS)).strftime("%Y-%m-%d")
    warmup = forecasts_for(source, name, prices, 1, early, refit_every, force, tag="_warmup", test_end=test_start)
    return pd.concat([warmup, preds])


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
    with_warmup = {a: var_forecasts(args.source, a, prices[a], args.test_start, args.refit_every, args.force, p)
                   for (a, h), p in all_preds.items() if h == 1}
    if args.forecast_only:
        return
    scores = pd.concat([E.score(p, h).merge(E.confidence_set(p, h), left_on="model", right_index=True)
                        .assign(asset=a, horizon=h) for (a, h), p in all_preds.items()])
    var = pd.concat([E.var_backtest(p, args.test_start).assign(asset=a) for a, p in with_warmup.items()])
    pairs = pd.concat([E.compare_pairs(p, h).assign(asset=a, horizon=h) for (a, h), p in all_preds.items()])
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    var.to_csv(RESULTS / "var_backtest.csv", index=False)
    pairs.to_csv(RESULTS / "pairwise_tests.csv", index=False)
    md = R.summary_markdown(scores, var, pairs, all_preds, args.source)
    (RESULTS / "summary.md").write_text(md)
    R.write_latex_tables(scores, var, Path("report/tables"))
    R.write_figures(scores, all_preds, Path("report/figures"))
    print(md)


if __name__ == "__main__":
    main()
