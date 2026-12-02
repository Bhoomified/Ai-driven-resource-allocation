"""The two contracts every model in the project follows. Do not change without a PR to main.

Forecasters (LightGBM, GRU, Chronos, baselines)
    predict_batch(y, ts, origins) -> np.ndarray of shape (len(origins), H, len(QUANTILES))
        y       : 1-D array of requests per minute for the whole trace
        ts      : pandas DatetimeIndex of the same length
        origins : indices t at which a forecast is issued (uses y[: t + 1] only)
        returns : quantiles of y[t + 1 .. t + H], in request counts, sorted by quantile

Policies (HPA, newsvendor, BACC-lite, Q-learning)
    decide(obs) -> int (new number of pods)
        obs is the dict produced by kubecast.sim.ClusterEnv
"""

from typing import Protocol

import numpy as np
import pandas as pd

from .config import load_config

_cfg = load_config()
H: int = _cfg["forecast"]["horizon"]
QUANTILES: list = _cfg["forecast"]["quantiles"]
Q_COLS = [f"q{int(round(q * 100)):02d}" for q in QUANTILES]   # q10, q50, q75, q90, q95, q98


class Forecaster(Protocol):
    name: str

    def predict_batch(self, y: np.ndarray, ts: pd.DatetimeIndex, origins: np.ndarray) -> np.ndarray: ...


class Policy(Protocol):
    name: str

    def decide(self, obs: dict) -> int: ...


def q_index(tau: float) -> int:
    """Index of a quantile level in QUANTILES (exact match required)."""
    for i, q in enumerate(QUANTILES):
        if abs(q - tau) < 1e-9:
            return i
    raise KeyError(f"quantile {tau} is not in {QUANTILES}")


def quantile_at(Q: np.ndarray, tau: float) -> np.ndarray:
    """Linear interpolation of a forecast array (..., len(QUANTILES)) at any level tau."""
    return np.apply_along_axis(lambda row: np.interp(tau, QUANTILES, row), -1, Q)
