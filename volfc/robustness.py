"""Robustness checks and the extension with recent data:

  python -m volfc.robustness               # ablation and robustness checks on the bundled data (offline)
  python -m volfc.robustness --extension   # S&P 500, NASDAQ and VIX from Yahoo Finance, 2008 to END

Forecasts are saved like those of volfc.run, whose saved forecasts are reused (run it first). Writes
results/robustness.csv or results/extension.csv and the matching LaTeX tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import data as D
from . import evaluate as E
from . import report as R
from .measures import parkinson
from .models import BoostingAll, BoostingVix, HARExtra, HARVix, LogHAR, core_models, robustness_models
from .run import RESULTS, forecasts_for

TABLES = Path("report/tables")
HORIZONS = (1, 5, 22)
START, REFIT = "2008-01-01", 63
END = "2026-11-30"           # last day used by the extension, fixed so that the results can be reproduced

LOG, GB, LIN, GB_ALL = (m.name for m in core_models())
Q1 = "Boosting against log-HAR, HAR inputs"
Q2 = "Boosting against the linear model, all inputs"
Q3 = "Linear model with extra inputs against log-HAR"

ABLATION = [("log-HAR + returns and negative parts", "Returns and their negative parts"),
            ("log-HAR + range, absolute return, gap", "Range, absolute return, overnight gap"),
            ("log-HAR + quarterly variance", "Quarterly variance"),
            (LIN, "All extra inputs")]
VARIANTS = [(Q1, "Regularised boosting", "Regularised boosting (HAR inputs)", LOG),
            (Q1, "Cross-validated bias correction", "Boosting, cross-validated bias correction (HAR inputs)", LOG),
            (Q2, "Regularised boosting", "Regularised boosting (all inputs)", LIN),
            (Q2, "Cross-validated bias correction", "Boosting, cross-validated bias correction (all inputs)", LIN),
            (Q2, "Without the overnight gap", "Gradient boosting (all inputs without gap)",
             "HAR + extra inputs without gap (linear)"),
            (Q3, "Without the overnight gap", "HAR + extra inputs without gap (linear)", LOG)]
MAIN = [(Q1, GB, LOG), (Q2, GB_ALL, LIN), (Q3, LIN, LOG)]


def _test(preds: pd.DataFrame, h: int, a: str, b: str, **labels) -> pd.DataFrame:
    return E.compare_pairs(preds, h, [(a, b)]).assign(horizon=h, **labels)


def robustness(force: bool) -> pd.DataFrame:
    rows = []
    for asset, px in D.load("bundled").items():
        for h in HORIZONS:
            print(f"robustness {asset}, h={h} ...", flush=True)
            args = ("bundled", asset, px, h, START, REFIT)
            main = forecasts_for(*args, False)
            extra = forecasts_for(*args, force, tag="_robustness", models=robustness_models())
            park = forecasts_for(*args, force, tag="_parkinson", models=core_models(), measure=parkinson)
            both = main.join(extra.drop(columns=["target", "ret_next"]))
            for model, label in ABLATION:
                rows.append(_test(both, h, model, LOG, block="Added to log-HAR", label=label, asset=asset))
            for block, a, b in MAIN:
                for label, p in (("Main results", main), ("2009–2018 only", main["2009":]),
                                 ("Parkinson variance", park)):
                    rows.append(_test(p, h, a, b, block=block, label=label, asset=asset))
            for block, label, a, b in VARIANTS:
                rows.append(_test(both, h, a, b, block=block, label=label, asset=asset))
    return pd.concat(rows, ignore_index=True)


def extension(force: bool) -> pd.DataFrame:
    raw = D.load_yahoo({"S&P 500": "^GSPC", "NASDAQ Composite": "^IXIC", "VIX": "^VIX"}, start="1999-01-01",
                       refresh=force)
    raw = {k: v.loc[:END] for k, v in raw.items()}
    vix = raw.pop("VIX").Close
    models = [*core_models(), HARVix(), BoostingVix()]
    rows = []
    for asset, px in raw.items():
        for h in HORIZONS:
            print(f"extension {asset}, h={h} ...", flush=True)
            p = forecasts_for("yahoo", asset, px, h, START, REFIT, force, tag="_vix", models=models, vix=vix)
            for period, q in (("2008–2018", p[:"2018"]), ("2019–2026", p["2019":])):
                for label, a, b in (("Boosting / log-HAR, HAR inputs", GB, LogHAR.name),
                                    ("Boosting / linear, all inputs", BoostingAll.name, HARExtra.name),
                                    ("Linear, extra inputs / log-HAR", HARExtra.name, LogHAR.name),
                                    ("Linear, extra inputs + VIX / same without VIX", HARVix.name, HARExtra.name),
                                    ("Boosting / linear, all inputs + VIX", BoostingVix.name, HARVix.name)):
                    rows.append(_test(q, h, a, b, block=period, label=label, asset=asset))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension", action="store_true", help="recent data and VIX (needs internet the first time)")
    ap.add_argument("--force", action="store_true", help="recompute saved forecasts (and re-download prices)")
    args = ap.parse_args()
    if args.extension:
        rows = extension(args.force)
        rows.to_csv(RESULTS / "extension.csv", index=False)
        R.write_ratio_table(rows, TABLES / "extension.tex")
    else:
        rows = robustness(args.force)
        rows.to_csv(RESULTS / "robustness.csv", index=False)
        ablation = rows.block == "Added to log-HAR"
        R.write_ratio_table(rows[ablation], TABLES / "ablation.tex")
        R.write_ratio_table(rows[~ablation].sort_values("block", key=lambda s: s.map({Q1: 0, Q2: 1, Q3: 2}),
                                                        kind="stable"), TABLES / "robustness.tex")
    print(rows.pivot_table(index=["block", "label"], columns=["asset", "horizon"], values="qlike_ratio",
                           sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
