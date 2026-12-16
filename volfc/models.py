"""Forecasting models. Each one is fitted on a training window and forecasts the average daily variance over
the next h days for every row of a test block, using only information available at that row's date."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL_FEATURES, HAR_FEATURES, NO_GAP_FEATURES, RANGE_FEATURES, RETURN_FEATURES, VIX_FEATURES

LOG_FEATURES = {"rv_d", "rv_w", "rv_m", "rv_q", "vix_var"}


def _log_x(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if c in LOG_FEATURES:
            X[c] = np.log(X[c])
    return X


class Forecaster:
    name = "base"
    group = ""

    def fit(self, train: pd.DataFrame, returns: pd.Series, horizon: int) -> Forecaster:
        return self

    def predict(self, test: pd.DataFrame, returns: pd.Series, horizon: int) -> np.ndarray:
        raise NotImplementedError


# --- simple benchmarks ----------------------------------------------------------------
class HistoricalMean(Forecaster):
    name, group = "Historical mean (1 year)", "Benchmarks"

    def predict(self, test, returns, horizon):
        return test["_rv_252"].to_numpy()


class EWMA(Forecaster):
    """RiskMetrics: sigma^2_{t+1} = lambda sigma^2_t + (1 - lambda) rv_t, lambda = 0.94; flat term structure."""
    name, group = "EWMA (RiskMetrics)", "Benchmarks"

    def predict(self, test, returns, horizon):
        return test["_ewma"].to_numpy()


# --- GARCH family (fitted on returns) ------------------------------------------------------
class _GarchBase(Forecaster):
    o = 0

    def fit(self, train, returns, horizon):
        from arch import arch_model
        self.end = train.index[-1]
        self.model = arch_model(100 * returns.dropna(), mean="Constant", vol="GARCH", p=1, o=self.o, q=1,
                                dist="t")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = self.model.fit(last_obs=self._next(returns, self.end), disp="off")
        # Squared close-to-close returns and the Garman-Klass proxy differ in scale (overnight gaps etc.),
        # so map the GARCH forecast onto the target with one scale factor fitted on the training window only:
        # mean target / mean forecast, using forecasts of the same horizon as the target.
        f = self._raw_forecast(train.index, horizon)
        ok = np.isfinite(f)
        self.scale = float(train["target"].to_numpy()[ok].mean() / f[ok].mean())
        return self

    def _raw_forecast(self, index, horizon):
        """Average variance over the next `horizon` days, forecast at the close of each day in `index`."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self.res.forecast(horizon=horizon, start=index[0], reindex=False, method="analytic")
        return fc.variance.reindex(index).mean(axis=1).to_numpy() / 1e4

    @staticmethod
    def _next(returns, date):
        idx = returns.index.get_indexer([date])[0]
        return returns.index[min(idx + 1, len(returns) - 1)]

    def predict(self, test, returns, horizon):
        return self.scale * self._raw_forecast(test.index, horizon)


class GARCH(_GarchBase):
    name, group, o = "GARCH(1,1)", "Classic econometrics", 0


class GJR(_GarchBase):
    name, group, o = "GJR-GARCH (asymmetric)", "Classic econometrics", 1


# --- HAR family ------------------------------------------------------------------------------
class HAR(Forecaster):
    """Corsi (2009) HAR-RV: target = b0 + bd rv_d + bw rv_w + bm rv_m, OLS in levels. The benchmark."""
    name, group = "HAR (Corsi 2009)", "Classic econometrics"

    def fit(self, train, returns, horizon):
        self.m = LinearRegression().fit(train[HAR_FEATURES], train.target)
        self.floor = float(train.target.quantile(0.01))
        return self

    def predict(self, test, returns, horizon):
        return np.maximum(self.m.predict(test[HAR_FEATURES]), self.floor)


class _LogModel(Forecaster):
    """Fit on log(target); predict exp(pred) times Duan's smearing factor to undo the log bias."""
    features = HAR_FEATURES

    def make(self):
        raise NotImplementedError

    def fit(self, train, returns, horizon):
        X, y = _log_x(train[self.features]), np.log(train.target)
        self.m = self.make().fit(X, y)
        self.smear = float(np.mean(np.exp(y - self.m.predict(X))))
        return self

    def predict(self, test, returns, horizon):
        return np.exp(self.m.predict(_log_x(test[self.features]))) * self.smear


class LogHAR(_LogModel):
    name, group = "HAR (log)", "Classic econometrics"

    def make(self):
        return LinearRegression()


class RandomForestHAR(_LogModel):
    name, group = "Random forest (HAR inputs)", "Same inputs as HAR"

    def make(self):
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=25, random_state=0, n_jobs=-1)

    def fit(self, train, returns, horizon):
        super().fit(train, returns, horizon)
        # In-sample residuals of a forest are too small; use the log-HAR smearing factor instead.
        self.smear = LogHAR().fit(train, returns, horizon).smear
        return self


class BoostingHAR(_LogModel):
    name, group = "Gradient boosting (HAR inputs)", "Same inputs as HAR"

    def make(self):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                             min_samples_leaf=40, random_state=0)


class HARExtra(_LogModel):
    name, group, features = "HAR + extra inputs (linear)", "Extra inputs", ALL_FEATURES

    def make(self):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


class BoostingAll(_LogModel):
    name, group, features = "Gradient boosting (all inputs)", "Extra inputs", ALL_FEATURES

    def make(self):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                             min_samples_leaf=40, random_state=0)


# --- variants for the robustness checks ----------------------------------------------------------
class _Regularised:
    """A much smaller boosted model: 4 leaves per tree, 100 trees, strong shrinkage. One setting, not tuned."""
    def make(self):
        return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.04, max_leaf_nodes=4,
                                             min_samples_leaf=100, l2_regularization=10, random_state=0)


class _CrossValidatedSmearing:
    """Log-bias correction from 5-fold cross-validated residuals (contiguous folds) instead of in-sample ones,
    which are too small for a flexible model."""
    def fit(self, train, returns, horizon):
        X, y = _log_x(train[self.features]), np.log(train.target)
        self.m = self.make().fit(X, y)
        self.smear = float(np.mean(np.exp(y - cross_val_predict(self.make(), X, y, cv=KFold(5)))))
        return self


class BoostingHARRegularised(_Regularised, BoostingHAR):
    name = "Regularised boosting (HAR inputs)"


class BoostingAllRegularised(_Regularised, BoostingAll):
    name = "Regularised boosting (all inputs)"


class BoostingHARSmear(_CrossValidatedSmearing, BoostingHAR):
    name = "Boosting, cross-validated bias correction (HAR inputs)"


class BoostingAllSmear(_CrossValidatedSmearing, BoostingAll):
    name = "Boosting, cross-validated bias correction (all inputs)"


class HARQuarter(HARExtra):
    name, features = "log-HAR + quarterly variance", HAR_FEATURES + ["rv_q"]


class HARReturns(HARExtra):
    name, features = "log-HAR + returns and negative parts", HAR_FEATURES + RETURN_FEATURES


class HARRange(HARExtra):
    name, features = "log-HAR + range, absolute return, gap", HAR_FEATURES + RANGE_FEATURES


class HARNoGap(HARExtra):
    name, features = "HAR + extra inputs without gap (linear)", NO_GAP_FEATURES


class BoostingNoGap(BoostingAll):
    name, features = "Gradient boosting (all inputs without gap)", NO_GAP_FEATURES


class HARVix(HARExtra):
    name, features = "HAR + extra inputs + VIX (linear)", VIX_FEATURES


class BoostingVix(BoostingAll):
    name, features = "Gradient boosting (all inputs + VIX)", VIX_FEATURES


BENCHMARK = "HAR (Corsi 2009)"


def all_models() -> list[Forecaster]:
    return [HistoricalMean(), EWMA(), GARCH(), GJR(), HAR(), LogHAR(),
            RandomForestHAR(), BoostingHAR(), HARExtra(), BoostingAll()]


def robustness_models() -> list[Forecaster]:
    return [HARQuarter(), HARReturns(), HARRange(), HARNoGap(), BoostingHARRegularised(), BoostingAllRegularised(),
            BoostingHARSmear(), BoostingAllSmear(), BoostingNoGap()]


def core_models() -> list[Forecaster]:
    """The four models behind the two questions of the study."""
    return [LogHAR(), BoostingHAR(), HARExtra(), BoostingAll()]
