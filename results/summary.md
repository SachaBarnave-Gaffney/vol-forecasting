# Volatility forecasting results (S&P 500 & NASDAQ, arch bundled data)

Out-of-sample period: Jan 2008 – Dec 2018. Target: average Garman–Klass daily variance over the next h days. Loss ratios < 1 = better than HAR. DM = Diebold–Mariano statistic vs HAR (negative = better), * p<0.05.

## Key findings

- Best model on average (QLIKE): **HAR + extra inputs (linear)**, 5.1% lower loss than log-HAR (15.2% lower loss than HAR in levels).
- Same inputs and same log target as log-HAR: gradient boosting 13.3% higher loss than log-HAR, random forest 10.7% higher loss than log-HAR → a flexible model alone did not help.
- Extra information in a linear model: 5.1% lower loss than log-HAR.
- Same extra information, flexible model: gradient boosting 18.3% higher loss than the linear model.
- Significantly better than HAR (Diebold–Mariano, QLIKE, 5%): GJR-GARCH (asymmetric) in 3/6 cases, HAR (log) in 5/6 cases, Random forest (HAR inputs) in 2/6 cases, Gradient boosting (HAR inputs) in 1/6 cases, HAR + extra inputs (linear) in 5/6 cases, Gradient boosting (all inputs) in 2/6 cases.
- Direct tests (Diebold–Mariano, QLIKE, significant at 5%): Random forest (HAR inputs) vs HAR (log): better in 0/6, worse in 5/6; Gradient boosting (HAR inputs) vs HAR (log): better in 0/6, worse in 6/6; HAR + extra inputs (linear) vs HAR (log): better in 4/6, worse in 0/6; Gradient boosting (all inputs) vs HAR + extra inputs (linear): better in 0/6, worse in 6/6.
- In the 90% Model Confidence Set (QLIKE): GARCH(1,1) in 2/6 cases, GJR-GARCH (asymmetric) in 3/6 cases, HAR (Corsi 2009) in 2/6 cases, HAR (log) in 2/6 cases, Random forest (HAR inputs) in 1/6 cases, Gradient boosting (HAR inputs) in 1/6 cases, HAR + extra inputs (linear) in 6/6 cases, Gradient boosting (all inputs) in 1/6 cases.
- MSE is less clear-cut: the MSE of HAR + extra inputs (linear) relative to HAR is 0.76–0.99 on the NASDAQ Composite, 1.09–1.48 on the S&P 500 (above 1 = worse).
- 99% VaR with filtered historical simulation, all models: S&P 500: 0/10 fail the Kupiec test and 9/10 the independence test (2–3 pairs of consecutive breaches), 9/10 the dynamic quantile test, 3/10 the Expected Shortfall test; NASDAQ Composite: 4/10 fail the Kupiec test and 2/10 the independence test (1–4 pairs of consecutive breaches), 6/10 the dynamic quantile test, 0/10 the Expected Shortfall test.

## QLIKE loss relative to HAR

| Model | NASDAQ Composite 1 day | NASDAQ Composite 1 week | NASDAQ Composite 1 month | S&P 500 1 day | S&P 500 1 week | S&P 500 1 month |
|---|---|---|---|---|---|---|
| Historical mean (1 year) | 1.638† | 1.744† | 1.478† | 1.879† | 2.211† | 1.721† |
| EWMA (RiskMetrics) | 1.047 | 0.992 | 1.024 | 1.107† | 1.133 | 1.150 |
| GARCH(1,1) | 0.992 | 0.955 | 0.971 | 1.017 | 1.003 | 0.975 |
| GJR-GARCH (asymmetric) | 0.923* | 0.886* | 0.968 | 0.942* | 0.910 | 0.966 |
| HAR (Corsi 2009) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| HAR (log) | 0.903* | 0.824* | 0.839* | 0.956* | 0.922* | 0.917 |
| Random forest (HAR inputs) | 0.944* | 0.884* | 0.903 | 1.048 | 1.069 | 1.096 |
| Gradient boosting (HAR inputs) | 0.986 | 0.887* | 0.917 | 1.090† | 1.098 | 1.106 |
| HAR + extra inputs (linear) | 0.841* | 0.781* | 0.827* | 0.887* | 0.854* | 0.896 |
| Gradient boosting (all inputs) | 0.899* | 0.826* | 0.937 | 0.990 | 1.080 | 1.307 |

## MSE loss relative to HAR

| Model | NASDAQ Composite 1 day | NASDAQ Composite 1 week | NASDAQ Composite 1 month | S&P 500 1 day | S&P 500 1 week | S&P 500 1 month |
|---|---|---|---|---|---|---|
| Historical mean (1 year) | 1.520† | 2.007† | 1.900† | 1.676† | 2.277† | 1.978† |
| EWMA (RiskMetrics) | 1.082 | 1.115 | 1.161 | 1.124 | 1.223 | 1.219 |
| GARCH(1,1) | 1.051 | 1.060 | 1.102 | 1.073 | 1.155 | 1.188 |
| GJR-GARCH (asymmetric) | 0.975 | 0.941 | 1.053 | 0.948 | 0.963 | 1.114 |
| HAR (Corsi 2009) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| HAR (log) | 0.976 | 0.956 | 0.993 | 0.993 | 1.024 | 0.999 |
| Random forest (HAR inputs) | 0.999 | 1.053 | 1.098 | 1.359 | 1.658 | 1.476 |
| Gradient boosting (HAR inputs) | 1.005 | 1.057 | 1.109 | 1.382 | 1.704 | 1.476 |
| HAR + extra inputs (linear) | 0.762 | 0.848 | 0.986 | 1.220 | 1.479 | 1.095 |
| Gradient boosting (all inputs) | 0.869* | 0.903 | 0.903 | 1.216 | 1.582 | 1.535 |

## Model Confidence Set p-values (QLIKE; 0.10 or more = in the 90% set)

| Model | NASDAQ Composite 1 day | NASDAQ Composite 1 week | NASDAQ Composite 1 month | S&P 500 1 day | S&P 500 1 week | S&P 500 1 month |
|---|---|---|---|---|---|---|
| Historical mean (1 year) | 0.000 | 0.000 | 0.017 | 0.000 | 0.001 | 0.025 |
| EWMA (RiskMetrics) | 0.001 | 0.002 | 0.082 | 0.000 | 0.004 | 0.079 |
| GARCH(1,1) | 0.000 | 0.002 | 0.295 | 0.000 | 0.008 | 0.658 |
| GJR-GARCH (asymmetric) | 0.001 | 0.013 | 0.295 | 0.016 | 0.203 | 0.658 |
| HAR (Corsi 2009) | 0.000 | 0.000 | 0.242 | 0.000 | 0.006 | 0.658 |
| HAR (log) | 0.001 | 0.001 | 0.499 | 0.001 | 0.003 | 0.573 |
| Random forest (HAR inputs) | 0.002 | 0.001 | 0.151 | 0.016 | 0.034 | 0.079 |
| Gradient boosting (HAR inputs) | 0.001 | 0.001 | 0.138 | 0.009 | 0.034 | 0.048 |
| HAR + extra inputs (linear) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Gradient boosting (all inputs) | 0.006 | 0.013 | 0.211 | 0.016 | 0.027 | 0.040 |

* significantly better than HAR, † significantly worse (5%).

## 99% one-day Value-at-Risk backtest

| Asset | Model | Method | Breaches / days | Rate (target 1%) | Kupiec p | Consecutive pairs | Independence p | Dynamic quantile p | ES p |
|---|---|---|---|---|---|---|---|---|---|
| S&P 500 | Historical mean (1 year) | Normal | 73/2768 | 2.64% | 0.000 | 7 | 0.003 | 0.000 | 0.000 |
| S&P 500 | Historical mean (1 year) | Filtered historical | 28/2768 | 1.01% | 0.951 | 2 | 0.032 | 0.000 | 0.123 |
| S&P 500 | EWMA (RiskMetrics) | Normal | 53/2768 | 1.91% | 0.000 | 4 | 0.021 | 0.000 | 0.000 |
| S&P 500 | EWMA (RiskMetrics) | Filtered historical | 35/2768 | 1.26% | 0.179 | 3 | 0.009 | 0.004 | 0.041 |
| S&P 500 | GARCH(1,1) | Normal | 65/2768 | 2.35% | 0.000 | 4 | 0.086 | 0.000 | 0.000 |
| S&P 500 | GARCH(1,1) | Filtered historical | 30/2768 | 1.08% | 0.662 | 3 | 0.004 | 0.005 | 0.074 |
| S&P 500 | GJR-GARCH (asymmetric) | Normal | 73/2768 | 2.64% | 0.000 | 3 | 0.461 | 0.000 | 0.000 |
| S&P 500 | GJR-GARCH (asymmetric) | Filtered historical | 33/2768 | 1.19% | 0.324 | 2 | 0.063 | 0.060 | 0.293 |
| S&P 500 | HAR (Corsi 2009) | Normal | 49/2768 | 1.77% | 0.000 | 3 | 0.066 | 0.006 | 0.000 |
| S&P 500 | HAR (Corsi 2009) | Filtered historical | 21/2768 | 0.76% | 0.183 | 2 | 0.009 | 0.023 | 0.130 |
| S&P 500 | HAR (log) | Normal | 50/2768 | 1.81% | 0.000 | 3 | 0.074 | 0.000 | 0.000 |
| S&P 500 | HAR (log) | Filtered historical | 24/2768 | 0.87% | 0.472 | 2 | 0.017 | 0.033 | 0.033 |
| S&P 500 | Random forest (HAR inputs) | Normal | 40/2768 | 1.45% | 0.027 | 3 | 0.021 | 0.000 | 0.000 |
| S&P 500 | Random forest (HAR inputs) | Filtered historical | 26/2768 | 0.94% | 0.746 | 3 | 0.001 | 0.006 | 0.206 |
| S&P 500 | Gradient boosting (HAR inputs) | Normal | 43/2768 | 1.55% | 0.007 | 3 | 0.032 | 0.009 | 0.000 |
| S&P 500 | Gradient boosting (HAR inputs) | Filtered historical | 23/2768 | 0.83% | 0.357 | 2 | 0.014 | 0.029 | 0.170 |
| S&P 500 | HAR + extra inputs (linear) | Normal | 64/2768 | 2.31% | 0.000 | 3 | 0.259 | 0.000 | 0.000 |
| S&P 500 | HAR + extra inputs (linear) | Filtered historical | 30/2768 | 1.08% | 0.662 | 2 | 0.043 | 0.028 | 0.037 |
| S&P 500 | Gradient boosting (all inputs) | Normal | 47/2768 | 1.70% | 0.001 | 3 | 0.053 | 0.004 | 0.000 |
| S&P 500 | Gradient boosting (all inputs) | Filtered historical | 26/2768 | 0.94% | 0.746 | 2 | 0.023 | 0.047 | 0.242 |
| NASDAQ Composite | Historical mean (1 year) | Normal | 73/2768 | 2.64% | 0.000 | 5 | 0.056 | 0.000 | 0.000 |
| NASDAQ Composite | Historical mean (1 year) | Filtered historical | 40/2768 | 1.45% | 0.027 | 4 | 0.002 | 0.000 | 0.170 |
| NASDAQ Composite | EWMA (RiskMetrics) | Normal | 58/2768 | 2.10% | 0.000 | 4 | 0.039 | 0.000 | 0.000 |
| NASDAQ Composite | EWMA (RiskMetrics) | Filtered historical | 47/2768 | 1.70% | 0.001 | 3 | 0.053 | 0.001 | 0.128 |
| NASDAQ Composite | GARCH(1,1) | Normal | 65/2768 | 2.35% | 0.000 | 3 | 0.278 | 0.000 | 0.000 |
| NASDAQ Composite | GARCH(1,1) | Filtered historical | 42/2768 | 1.52% | 0.011 | 2 | 0.164 | 0.003 | 0.623 |
| NASDAQ Composite | GJR-GARCH (asymmetric) | Normal | 68/2768 | 2.46% | 0.000 | 2 | 0.800 | 0.000 | 0.000 |
| NASDAQ Composite | GJR-GARCH (asymmetric) | Filtered historical | 36/2768 | 1.30% | 0.129 | 2 | 0.090 | 0.030 | 0.680 |
| NASDAQ Composite | HAR (Corsi 2009) | Normal | 52/2768 | 1.88% | 0.000 | 2 | 0.354 | 0.001 | 0.000 |
| NASDAQ Composite | HAR (Corsi 2009) | Filtered historical | 31/2768 | 1.12% | 0.534 | 1 | 0.360 | 0.014 | 0.347 |
| NASDAQ Composite | HAR (log) | Normal | 58/2768 | 2.10% | 0.000 | 3 | 0.161 | 0.000 | 0.001 |
| NASDAQ Composite | HAR (log) | Filtered historical | 40/2768 | 1.45% | 0.027 | 1 | 0.609 | 0.059 | 0.394 |
| NASDAQ Composite | Random forest (HAR inputs) | Normal | 52/2768 | 1.88% | 0.000 | 3 | 0.091 | 0.000 | 0.000 |
| NASDAQ Composite | Random forest (HAR inputs) | Filtered historical | 35/2768 | 1.26% | 0.179 | 2 | 0.080 | 0.053 | 0.293 |
| NASDAQ Composite | Gradient boosting (HAR inputs) | Normal | 57/2768 | 2.06% | 0.000 | 3 | 0.147 | 0.000 | 0.000 |
| NASDAQ Composite | Gradient boosting (HAR inputs) | Filtered historical | 37/2768 | 1.34% | 0.090 | 3 | 0.013 | 0.014 | 0.350 |
| NASDAQ Composite | HAR + extra inputs (linear) | Normal | 59/2768 | 2.13% | 0.000 | 2 | 0.532 | 0.000 | 0.000 |
| NASDAQ Composite | HAR + extra inputs (linear) | Filtered historical | 37/2768 | 1.34% | 0.090 | 1 | 0.521 | 0.089 | 0.280 |
| NASDAQ Composite | Gradient boosting (all inputs) | Normal | 52/2768 | 1.88% | 0.000 | 2 | 0.354 | 0.005 | 0.000 |
| NASDAQ Composite | Gradient boosting (all inputs) | Filtered historical | 32/2768 | 1.16% | 0.421 | 1 | 0.385 | 0.250 | 0.156 |
