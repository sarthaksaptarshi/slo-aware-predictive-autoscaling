"""Quantile workload forecaster.

The forecaster predicts the demand ``lead`` steps ahead (to cover replica
start-up latency) as a *predictive distribution*, by fitting one gradient-
boosted quantile-regression model per target quantile.  Exposing the full set
of quantiles -- rather than a single point forecast -- is what lets the scaling
policy expose an operator-tunable service-quantile knob ``tau`` that traces the
whole SLO-violation / over-provisioning Pareto frontier (see autoscalers.py).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


LAGS = (1, 2, 3, 5, 10, 15, 30, 60)
ROLL = (5, 15, 60)


def _features(demand: np.ndarray, dt_s: int):
    """Build a causal feature matrix (no look-ahead) for every index."""
    n = len(demand)
    step_day = int(round(1440 / (dt_s / 60)))
    feats = {}
    for L in LAGS:
        x = np.full(n, np.nan)
        x[L:] = demand[:-L]
        feats[f"lag{L}"] = x
    # causal rolling mean over the w samples ending at t-1
    c = np.cumsum(np.insert(demand, 0, 0.0))        # c[i] = sum(demand[:i])
    for w in ROLL:
        rm = np.full(n, np.nan)
        # mean of demand[t-w : t]  (strictly before t)
        idx = np.arange(w, n)
        rm[idx] = (c[idx] - c[idx - w]) / w
        feats[f"rollmean{w}"] = rm
    # causal rolling std over the same window
    c2 = np.cumsum(np.insert(demand ** 2, 0, 0.0))
    for w in ROLL:
        rs = np.full(n, np.nan)
        idx = np.arange(w, n)
        mean = (c[idx] - c[idx - w]) / w
        var = (c2[idx] - c2[idx - w]) / w - mean ** 2
        rs[idx] = np.sqrt(np.clip(var, 0.0, None))
        feats[f"rollstd{w}"] = rs
    # same-time-yesterday
    sy = np.full(n, np.nan)
    if n > step_day:
        sy[step_day:] = demand[:-step_day]
    feats["day_lag"] = sy
    # calendar encodings
    minutes = np.arange(n) * (dt_s / 60)
    tod = (minutes % 1440) / 1440.0
    dow = ((minutes // 1440) % 7) / 7.0
    feats["tod_sin"] = np.sin(2 * np.pi * tod)
    feats["tod_cos"] = np.cos(2 * np.pi * tod)
    feats["dow_sin"] = np.sin(2 * np.pi * dow)
    feats["dow_cos"] = np.cos(2 * np.pi * dow)
    X = np.column_stack([feats[k] for k in feats])
    return X, list(feats.keys())


class QuantileForecaster:
    """Direct multi-horizon quantile forecaster.

    Trains one :class:`GradientBoostingRegressor` with the pinball loss per
    requested quantile, predicting demand ``lead`` steps ahead.
    """

    def __init__(self, lead: int, quantiles, n_estimators: int = 300,
                 max_depth: int = 3, learning_rate: float = 0.05,
                 subsample: float = 0.8, seed: int = 0):
        self.lead = int(lead)
        self.quantiles = list(quantiles)
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=learning_rate, subsample=subsample,
                           random_state=seed)
        self.models = {}
        self.cols = None

    def fit(self, demand_train: np.ndarray, dt_s: int):
        X, self.cols = _features(demand_train, dt_s)
        n = len(demand_train)
        y = np.full(n, np.nan)
        y[:n - self.lead] = demand_train[self.lead:]
        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        Xf, yf = X[mask], y[mask]
        for q in self.quantiles:
            m = GradientBoostingRegressor(loss="quantile", alpha=q,
                                          **self.params)
            m.fit(Xf, yf)
            self.models[q] = m
        return self

    def predict_quantiles(self, demand_hist: np.ndarray, dt_s: int):
        """Return dict ``{quantile: array}`` of lead-step-ahead forecasts.

        Forecast at index ``t`` predicts demand at ``t + lead`` using only
        information available up to ``t`` (causal features).
        """
        X, _ = _features(demand_hist, dt_s)
        out = {}
        valid = ~np.isnan(X).any(axis=1)
        for q, m in self.models.items():
            pred = np.full(len(demand_hist), np.nan)
            pred[valid] = m.predict(X[valid])
            # fall back to persistence where features are unavailable
            pred[~valid] = demand_hist[~valid]
            out[q] = np.clip(pred, 0.0, None)
        return out


def pinball_loss(y_true, y_pred, q):
    d = y_true - y_pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def mase(y_true, y_pred, season):
    naive = np.mean(np.abs(y_true[season:] - y_true[:-season])) + 1e-9
    return float(np.mean(np.abs(y_true - y_pred)) / naive)
