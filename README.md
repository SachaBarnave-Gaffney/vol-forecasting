# Is it the model or the information? Forecasting stock-index volatility

[![CI](https://github.com/SachaBarnave-Gaffney/vol-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/SachaBarnave-Gaffney/vol-forecasting/actions/workflows/ci.yml)

Ten volatility forecasts for the **S&P 500** and **NASDAQ Composite**, compared strictly out of sample over
**2008–2018** (2,768 trading days) at 1-day, 1-week and 1-month horizons: benchmarks, GARCH, GJR-GARCH, HAR
(Corsi 2009) and tree-based machine learning. Gradient boosting is run **twice**: with exactly the inputs
of the HAR benchmark (to test the *model*), and with extra inputs (to test the *information*). The forecasts are
then turned into a 99% Value-at-Risk and Expected Shortfall and backtested. An extension adds the VIX and data up to
November 2026.

📄 **Report:** [`report/report.pdf`](report/report.pdf) · 📊 **All numbers:** [`results/summary.md`](results/summary.md)

![QLIKE loss relative to HAR](report/figures/qlike_ratios.png)

## Main results (real data, 2008–2018)

| Comparison (QLIKE loss, average over 2 indices × 3 horizons) | Result |
|---|---|
| Gradient boosting vs log-HAR, **same inputs** | 13.3% *higher* loss, significantly worse in 6/6 cases |
| Gradient boosting vs linear model, **same extra inputs** | 18.3% *higher* loss, significantly worse in 6/6 cases |
| Linear model with **extra inputs** vs log-HAR | **5.1% lower** loss, significant at 1 day and 1 week, not at 1 month |
| Log-HAR vs HAR in levels | 10.6% lower loss |

**Answer:** with the information held fixed, tree-based models did **not** beat the linear models. The useful extra
information is **past returns** (the leverage effect), which give the whole gain; a longer variance history adds nothing.
The linear model with extra inputs is the only one in the 90% Model Confidence Set in all six cases.

**Robustness.** Boosting stays behind the linear model with stronger regularisation, a cross-validated bias correction,
another variance estimator, no overnight gap, and without 2008. **On 2019–2026 the gap is much smaller** (3% with the same
inputs, 7% with extra inputs) and mostly not significant: boosting is no better, but no longer clearly worse. Adding the
VIX lowers the linear model's S&P 500 loss by a further 6–10% at 1 day and 1 week.

**MSE is less clear-cut.** The best QLIKE model has a lower MSE than HAR on the NASDAQ (ratios 0.76–0.99) but a
higher one on the S&P 500 (1.09–1.48, not statistically significant). This comes from 2008: from 2009 on, its MSE is
below HAR's on the S&P 500 at all three horizons.

**Risk (2008–2018, crisis included).** With normal quantiles every model breaches its 99% VaR too often (1.4–2.6% of days).
Filtered historical simulation corrects the number of breaches on the S&P 500 (10/10 pass the Kupiec test) but less well on
the NASDAQ (6/10), and breaches stay partly predictable (the dynamic quantile test rejects 15 of 20 cases).

The two indices are highly correlated (0.89 for daily returns), so the six cases are not independent confirmations.

## Method

- **Target:** average Garman–Klass daily variance over the next *h* = 1, 5, 22 trading days.
- **No look-ahead:** every model is re-fitted each quarter on data whose target window ended before the first
  forecast day; features at day *t* use only data up to the close of *t* (tested in `tests/`).
- **Scoring:** QLIKE (Patton 2011) and MSE; Diebold–Mariano tests with a Newey–West variance, against HAR and
  directly between models that differ only in flexibility or only in inputs; Model Confidence Set.
- **VaR and ES:** normal vs filtered historical simulation, initialised on 2004–2007 forecasts; Kupiec, Christoffersen,
  dynamic quantile and McNeil–Frey tests.
- Hyper-parameters fixed before looking at the test period. One later correction: the GARCH scale factor is now
  fitted at the same horizon as the target (it was fitted on one-day variances, which penalised GARCH at 1 month).
  The robustness checks were designed after the main results were known.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -c requirements-lock.txt   # exact versions used (Python 3.12+)
python -m volfc.run --force              # recompute everything on the bundled data (offline, ~4 min)
python -m volfc.robustness               # ablation and robustness checks (from saved forecasts)
python -m volfc.robustness --extension   # VIX and data to Nov 2026 (downloads prices from Yahoo Finance)
python -m volfc.run                      # only rebuild tables and figures from the saved forecasts
pytest -q && ruff check .
(cd report && pdflatex report.tex && pdflatex report.tex)      # rebuild the PDF
```

To try other data: `python -m volfc.run --source yahoo --test-start 2012-01-01 --force` downloads 6 indices from
Yahoo Finance up to today. It overwrites the tables and figures in `results/` and `report/`, while the text of the
report describes the bundled data only.

## Structure

```
volfc/
  data.py       # bundled (arch) or Yahoo Finance OHLC
  measures.py   # Garman–Klass, Parkinson, QLIKE, MSE
  features.py   # HAR inputs, extra inputs, h-day-ahead target (no look-ahead)
  models.py     # 10 models with one interface, and their variants
  evaluate.py   # expanding-window forecasts, Diebold–Mariano, Model Confidence Set, VaR and ES backtest
  robustness.py # ablation, robustness checks, extension with the VIX and recent data
  report.py     # findings, LaTeX tables, figures
  run.py        # CLI
report/report.tex  # write-up (tables generated from the results)
tests/             # 25 tests: estimator, losses, no look-ahead, no training overlap, DM, MCS, VaR and ES tests
```

## Limitations

Two US indices; a daily range-based proxy instead of intraday realised variance; tree-based models only, with two
settings for boosting; quarterly re-estimation. Next: intraday data, more asset classes, a panel of stocks.

## Acknowledgement

[Claude Code](https://claude.com/claude-code) (Anthropic) was used to help with coding, to review the project and to edit
the report.

## Author

Sacha Barnave-Gaffney, EPFL · [github.com/SachaBarnave-Gaffney](https://github.com/SachaBarnave-Gaffney) · MIT licence
