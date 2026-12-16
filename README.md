# Is it the model or the information? Forecasting stock-index volatility

[![CI](https://github.com/SachaBarnave-Gaffney/vol-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/SachaBarnave-Gaffney/vol-forecasting/actions/workflows/ci.yml)

Ten volatility forecasts for the **S&P 500** and **NASDAQ Composite**, compared strictly out of sample over
**2008–2018** (2,768 trading days) at 1-day, 1-week and 1-month horizons: benchmarks, GARCH, GJR-GARCH, HAR
(Corsi 2009) and tree-based machine learning. Machine-learning models are run **twice**: with exactly the inputs
of the HAR benchmark (to test the *model*), and with extra inputs (to test the *information*). The forecasts are
then turned into a 99% Value-at-Risk and backtested.

📄 **Report:** [`report/report.pdf`](report/report.pdf) · 📊 **All numbers:** [`results/summary.md`](results/summary.md)

![QLIKE loss relative to HAR](report/figures/qlike_ratios.png)

## Main results (real data, 2008–2018)

| | QLIKE loss vs HAR, averaged over 2 indices × 3 horizons |
|---|---|
| HAR + extra inputs (linear) — **best** | **15.2% lower**, significantly better than HAR in 5/6 cases |
| Log-HAR | 10.6% lower |
| GJR-GARCH | 6.7% lower |
| Gradient boosting, same inputs as log-HAR | 13.3% *higher* than log-HAR, significantly worse in 6/6 cases |
| Gradient boosting, same extra inputs as the linear model | 18.3% *higher* than the linear model, significantly worse in 6/6 cases |

**Answer:** with the information held fixed, the flexible ML models did **not** beat the linear HAR models. The
gains came from better **information** (returns and the leverage effect, longer history) and a better
**specification** (logs), not from a more flexible model. The two indices are highly
correlated (0.89 for daily returns), so the six cases are not six independent confirmations.

**MSE is less clear-cut.** The best QLIKE model has a lower MSE than HAR on the NASDAQ (ratios 0.76–0.99) but a
higher one on the S&P 500 (1.22, 1.48 and 1.09 at 1 day, 1 week and 1 month; not statistically significant). This
comes from 2008: from 2009 on, its MSE is below HAR's on the S&P 500 at all three horizons.

**Risk.** With normal quantiles most models breach their 99% VaR too often (up to 2.4% of days instead of 1%).
Filtered historical simulation corrects the *number* of breaches (19 of 20 model–index pairs pass the Kupiec test)
but not their *timing*: on the S&P 500 all ten models fail the Christoffersen independence test, so breaches still
cluster.

## Method

- **Target:** average Garman–Klass daily variance over the next *h* = 1, 5, 22 trading days.
- **No look-ahead:** every model is re-fitted each quarter on data whose target window ended before the first
  forecast day; features at day *t* use only data up to the close of *t* (tested in `tests/`).
- **Scoring:** QLIKE (Patton 2011) and MSE; Diebold–Mariano tests with a Newey–West variance, against HAR and
  directly between models that differ only in flexibility or only in inputs.
- **VaR:** normal vs filtered historical simulation; Kupiec and Christoffersen tests.
- Hyper-parameters fixed before looking at the test period. One later correction: the GARCH scale factor is now
  fitted at the same horizon as the target (it was fitted on one-day variances, which penalised GARCH at 1 month).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -c requirements-lock.txt   # exact versions used (Python 3.12+)
python -m volfc.run --force              # recompute everything on the bundled data (offline, ~4 min)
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
  models.py     # 10 models with one interface
  evaluate.py   # expanding-window forecasts, Diebold–Mariano, VaR backtest
  report.py     # findings, LaTeX tables, figures
  run.py        # CLI
report/report.tex  # 5-page write-up (tables and findings generated from the results)
tests/             # 19 tests: estimator, losses, no look-ahead, no training overlap, DM, VaR tests
```

## Limitations

Two US indices; a daily range-based proxy instead of intraday realised variance; quarterly re-estimation; one
fixed set of hyper-parameters. Next: intraday data, more asset classes, the Model Confidence Set.

## Acknowledgement

[Claude Code](https://claude.com/claude-code) (Anthropic) was used to help with coding and general review.

## Author

Sacha Barnave-Gaffney, EPFL · [github.com/SachaBarnave-Gaffney](https://github.com/SachaBarnave-Gaffney) · MIT licence
