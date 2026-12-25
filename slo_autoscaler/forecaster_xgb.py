"""GPU-capable quantile forecaster (XGBoost).

Drop-in replacement for :class:`slo_autoscaler.forecaster.QuantileForecaster`
with the same ``fit`` / ``predict_quantiles`` interface, but it trains a *single*
XGBoost model that emits all requested quantiles at once (XGBoost >= 2.0
``reg:quantileerror`` with a ``quantile_alpha`` vector).  This is both much
faster than fitting one gradient-boosted model per quantile and able to run on a
GPU via ``device="cuda"``.

GPU note: a GPU helps mainly when the training matrix is large (real cluster
traces with millions of rows).  On the small calibrated-synthetic matrices the
single-model trick is the real speed-up; the GPU adds little there.
"""
from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor

from .forecaster import _features, pinball_loss, mase  # reuse feature builder


class QuantileForecasterXGB:
    def __init__(self, lead: int, quantiles, n_estimators: int = 300,
                 max_depth: int = 4, learning_rate: float = 0.05,
                 subsample: float = 0.8, device: str = "cpu", seed: int = 0):
        self.lead = int(lead)
        self.quantiles = np.asarray(sorted(quantiles), dtype=float)
        self.device = device
        self.model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=self.quantiles,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            tree_method="hist", device=device, random_state=seed,
            n_jobs=0,
        )
        self.cols = None

    def fit(self, demand_train: np.ndarray, dt_s: int):
        X, self.cols = _features(demand_train, dt_s)
        n = len(demand_train)
        y = np.full(n, np.nan)
        y[:n - self.lead] = demand_train[self.lead:]
        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        self.model.fit(X[mask], y[mask])
        return self

    def predict_quantiles(self, demand_hist: np.ndarray, dt_s: int):
        X, _ = _features(demand_hist, dt_s)
        valid = ~np.isnan(X).any(axis=1)
        pred = np.full((len(demand_hist), len(self.quantiles)), np.nan)
        pred[valid] = self.model.predict(X[valid])
        # enforce monotone non-crossing quantiles row-wise
        pred = np.sort(pred, axis=1)
        out = {}
        for j, q in enumerate(self.quantiles):
            col = pred[:, j].copy()
            col[~valid] = demand_hist[~valid]
            out[float(q)] = np.clip(col, 0.0, None)
        return out
