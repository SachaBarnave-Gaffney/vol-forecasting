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
| Gradient boosting, same inputs as log-HAR | 13.2% *higher* than log-HAR |
| Gradient boosting, same extra inputs as the linear model | 18.0% *higher* than the linear model |

**Answer:** with the information held fixed, the flexible ML models did **not** beat the linear HAR models. The
gains came from better **information** (returns and the leverage effect, longer history) and a better
**specification** (logs), not from a more flexible model. For risk: with normal quantiles most models breach their 99% VaR too often
(up to 2.6% of days instead of 1%), while filtered historical simulation passes the Kupiec test for every
model in the report table.

## Method

- **Target:** average Garman–Klass daily variance over the next *h* = 1, 5, 22 trading days.
- **No look-ahead:** every model is re-fitted each quarter on data whose target window ended before the first
  forecast day; features at day *t* use only data up to the close of *t* (tested in `tests/`).
- **Scoring:** QLIKE (Patton 2011) and MSE; Diebold–Mariano tests against HAR with a Newey–West variance.
- **VaR:** normal vs filtered historical simulation; Kupiec and Christoffersen tests.
- Hyper-parameters fixed before looking at the test period.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m volfc.run                      # bundled S&P 500 + NASDAQ data (offline, ~4 min)
python -m volfc.run --source yahoo --test-start 2012-01-01   # 6 indices from Yahoo Finance up to today
pytest -q && ruff check .
cd report && pdflatex report.tex         # rebuild the PDF from the new tables and figures
```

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
tests/             # 13 tests: estimator, losses, no look-ahead, DM, Kupiec, Christoffersen
```

## Limitations

Two US indices; a daily range-based proxy instead of intraday realised variance; quarterly re-estimation; one
fixed set of hyper-parameters. Next: intraday data, more asset classes, the Model Confidence Set.

MIT licence.
