# Volatility forecasting results (S&P 500 & NASDAQ, arch bundled data)

Out-of-sample period: Jan 2008 – Dec 2018. Target: average Garman–Klass daily variance over the next h days. Loss ratios < 1 = better than HAR. DM = Diebold–Mariano statistic vs HAR (negative = better), * p<0.05.

## Key findings

- Best model on average (QLIKE): **HAR + extra inputs (linear)**, 15.2% lower loss than HAR.
- Same inputs and same log target as log-HAR: gradient boosting 13.3% higher loss than log-HAR, random forest 10.7% higher loss than log-HAR → a flexible model alone did not help.
- Extra information in a linear model (returns, leverage, longer history): 5.1% lower loss than log-HAR.
- Same extra information, flexible model: gradient boosting 18.3% higher loss than the linear model.
- Significantly better than HAR (Diebold–Mariano, QLIKE, 5%): GJR-GARCH (asymmetric) in 3/6 cases, HAR (log) in 5/6 cases, Random forest (HAR inputs) in 2/6 cases, Gradient boosting (HAR inputs) in 1/6 cases, HAR + extra inputs (linear) in 5/6 cases, Gradient boosting (all inputs) in 2/6 cases.
- Direct tests (Diebold–Mariano, QLIKE, significant at 5%): Random forest (HAR inputs) vs HAR (log): better in 0/6, worse in 5/6; Gradient boosting (HAR inputs) vs HAR (log): better in 0/6, worse in 6/6; HAR + extra inputs (linear) vs HAR (log): better in 4/6, worse in 0/6; Gradient boosting (all inputs) vs HAR + extra inputs (linear): better in 0/6, worse in 6/6.
- MSE is less clear-cut: the MSE of HAR + extra inputs (linear) relative to HAR is 0.76–0.99 on the NASDAQ Composite, 1.09–1.48 on the S&P 500 (above 1 = worse).
- 99% VaR with filtered historical simulation, all models: S&P 500: 0/10 fail the Kupiec test and 10/10 fail the independence test (clustered breaches); NASDAQ Composite: 1/10 fail the Kupiec test and 3/10 fail the independence test (clustered breaches).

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

* significantly better than HAR, † significantly worse (5%).

## 99% one-day Value-at-Risk backtest

| Asset | Model | Method | Breaches / days | Rate (target 1%) | Kupiec p | Independence p |
|---|---|---|---|---|---|---|
| S&P 500 | Historical mean (1 year) | Normal | 54/2518 | 2.14% | 0.000 | 0.001 |
| S&P 500 | Historical mean (1 year) | Filtered historical | 29/2518 | 1.15% | 0.455 | 0.004 |
| S&P 500 | EWMA (RiskMetrics) | Normal | 45/2518 | 1.79% | 0.000 | 0.009 |
| S&P 500 | EWMA (RiskMetrics) | Filtered historical | 27/2518 | 1.07% | 0.719 | 0.002 |
| S&P 500 | GARCH(1,1) | Normal | 51/2518 | 2.03% | 0.000 | 0.106 |
| S&P 500 | GARCH(1,1) | Filtered historical | 27/2518 | 1.07% | 0.719 | 0.002 |
| S&P 500 | GJR-GARCH (asymmetric) | Normal | 61/2518 | 2.42% | 0.000 | 0.257 |
| S&P 500 | GJR-GARCH (asymmetric) | Filtered historical | 28/2518 | 1.11% | 0.579 | 0.039 |
| S&P 500 | HAR (Corsi 2009) | Normal | 32/2518 | 1.27% | 0.190 | 0.007 |
| S&P 500 | HAR (Corsi 2009) | Filtered historical | 25/2518 | 0.99% | 0.971 | 0.001 |
| S&P 500 | HAR (log) | Normal | 39/2518 | 1.55% | 0.010 | 0.024 |
| S&P 500 | HAR (log) | Filtered historical | 27/2518 | 1.07% | 0.719 | 0.033 |
| S&P 500 | Random forest (HAR inputs) | Normal | 25/2518 | 0.99% | 0.971 | 0.001 |
| S&P 500 | Random forest (HAR inputs) | Filtered historical | 23/2518 | 0.91% | 0.658 | 0.001 |
| S&P 500 | Gradient boosting (HAR inputs) | Normal | 28/2518 | 1.11% | 0.579 | 0.003 |
| S&P 500 | Gradient boosting (HAR inputs) | Filtered historical | 20/2518 | 0.79% | 0.282 | 0.000 |
| S&P 500 | HAR + extra inputs (linear) | Normal | 53/2518 | 2.10% | 0.000 | 0.129 |
| S&P 500 | HAR + extra inputs (linear) | Filtered historical | 24/2518 | 0.95% | 0.812 | 0.020 |
| S&P 500 | Gradient boosting (all inputs) | Normal | 29/2518 | 1.15% | 0.455 | 0.045 |
| S&P 500 | Gradient boosting (all inputs) | Filtered historical | 19/2518 | 0.75% | 0.196 | 0.007 |
| NASDAQ Composite | Historical mean (1 year) | Normal | 59/2518 | 2.34% | 0.000 | 0.061 |
| NASDAQ Composite | Historical mean (1 year) | Filtered historical | 36/2518 | 1.43% | 0.042 | 0.001 |
| NASDAQ Composite | EWMA (RiskMetrics) | Normal | 52/2518 | 2.07% | 0.000 | 0.025 |
| NASDAQ Composite | EWMA (RiskMetrics) | Filtered historical | 34/2518 | 1.35% | 0.094 | 0.086 |
| NASDAQ Composite | GARCH(1,1) | Normal | 55/2518 | 2.18% | 0.000 | 0.156 |
| NASDAQ Composite | GARCH(1,1) | Filtered historical | 32/2518 | 1.27% | 0.190 | 0.067 |
| NASDAQ Composite | GJR-GARCH (asymmetric) | Normal | 56/2518 | 2.22% | 0.000 | 0.524 |
| NASDAQ Composite | GJR-GARCH (asymmetric) | Filtered historical | 30/2518 | 1.19% | 0.349 | 0.371 |
| NASDAQ Composite | HAR (Corsi 2009) | Normal | 33/2518 | 1.31% | 0.135 | 0.076 |
| NASDAQ Composite | HAR (Corsi 2009) | Filtered historical | 28/2518 | 1.11% | 0.579 | 0.320 |
| NASDAQ Composite | HAR (log) | Normal | 44/2518 | 1.75% | 0.001 | 0.231 |
| NASDAQ Composite | HAR (log) | Filtered historical | 34/2518 | 1.35% | 0.094 | 0.483 |
| NASDAQ Composite | Random forest (HAR inputs) | Normal | 39/2518 | 1.55% | 0.010 | 0.024 |
| NASDAQ Composite | Random forest (HAR inputs) | Filtered historical | 29/2518 | 1.15% | 0.455 | 0.045 |
| NASDAQ Composite | Gradient boosting (HAR inputs) | Normal | 44/2518 | 1.75% | 0.001 | 0.047 |
| NASDAQ Composite | Gradient boosting (HAR inputs) | Filtered historical | 30/2518 | 1.19% | 0.349 | 0.005 |
| NASDAQ Composite | HAR + extra inputs (linear) | Normal | 49/2518 | 1.95% | 0.000 | 0.339 |
| NASDAQ Composite | HAR + extra inputs (linear) | Filtered historical | 28/2518 | 1.11% | 0.579 | 0.320 |
| NASDAQ Composite | Gradient boosting (all inputs) | Normal | 42/2518 | 1.67% | 0.002 | 0.195 |
| NASDAQ Composite | Gradient boosting (all inputs) | Filtered historical | 26/2518 | 1.03% | 0.870 | 0.272 |
