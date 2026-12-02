"""Simple quantile forecasters (Bhoomi). They need no training and let the simulator
and Q-learning work before the LightGBM / GRU forecasts are ready."""

from __future__ import annotations

import numpy as np

from kubecast.conformal import monotone
from kubecast.interfaces import H, QUANTILES


class NaiveQuantile:
    """Last value for every quantile. Meant to be used with ACI, which turns it into a band."""

    name = "naive"

    def predict_batch(self, y, ts, origins):
        last = y[np.asarray(origins)][:, None, None]
        return np.broadcast_to(last, (len(origins), H, len(QUANTILES))).astype(float).copy()


class SeasonalNaiveQuantile:
    """Same minute yesterday, times empirical quantiles of the day-over-day ratio (fitted on train)."""

    name = "seasonal_naive"

    def __init__(self, season=1440):
        self.season = season
        self.ratio_q = np.ones(len(QUANTILES))

    def fit(self, y, train_rng):
        lo, hi = max(train_rng[0], self.season), train_rng[1]
        r = (y[lo:hi] + 1) / (y[lo - self.season : hi - self.season] + 1)
        self.ratio_q = np.quantile(r, QUANTILES)
        return self

    def predict_batch(self, y, ts, origins):
        o = np.asarray(origins)[:, None] + np.arange(1, H + 1)[None, :]
        prev = np.where(o - self.season >= 0, y[np.clip(o - self.season, 0, len(y) - 1)], y[np.asarray(origins)][:, None])
        return monotone((prev[..., None] + 1) * self.ratio_q[None, None, :] - 1)
