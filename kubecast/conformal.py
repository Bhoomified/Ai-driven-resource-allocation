"""Calibration of quantile forecasts.

OneSidedConformal (offline, on the validation period)
    For each quantile level tau and horizon h, the score is s = y - q_tau.
    The offset c is the ceil((n + 1) * tau)-th smallest score, so that
    P(y <= q_tau + c) >= tau on exchangeable data. Applying it to every level
    also calibrates the 80% band [q10, q90].

ACI (online, Gibbs and Candes 2021)
    Keeps a target level per (tau, h) and nudges it after every observed outcome:
        level <- level + gamma * (tau - 1{y <= calibrated q})
    The offset is then the rolling empirical quantile of recent scores at that level.
    Long-run coverage converges to tau even when the data drift.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .interfaces import QUANTILES


def _conformal_quantile(scores: np.ndarray, tau: float) -> float:
    s = np.sort(scores[~np.isnan(scores)])
    n = len(s)
    if n == 0:
        return 0.0
    k = int(np.ceil((n + 1) * tau)) - 1
    return float(s[min(max(k, 0), n - 1)])


def monotone(Q: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.maximum(Q, 0), axis=-1)


class OneSidedConformal:
    def __init__(self):
        self.offsets = None   # (H, len(QUANTILES))

    def fit(self, Q_val: np.ndarray, Y_val: np.ndarray) -> "OneSidedConformal":
        H, K = Q_val.shape[1], Q_val.shape[2]
        self.offsets = np.zeros((H, K))
        for h in range(H):
            for k, tau in enumerate(QUANTILES):
                self.offsets[h, k] = _conformal_quantile(Y_val[:, h] - Q_val[:, h, k], tau)
        return self

    def apply(self, Q: np.ndarray) -> np.ndarray:
        return monotone(Q + self.offsets[None])

    def to_dict(self):
        return {"offsets": self.offsets.tolist(), "quantiles": QUANTILES}

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.offsets = np.asarray(d["offsets"])
        return c


class ACI:
    """Online calibration with delayed feedback: a forecast for t+h is scored when y[t+h] arrives."""

    def __init__(self, H: int, gamma: float = 0.005, window: int = 1440, init_scores: np.ndarray | None = None):
        self.H, self.K, self.gamma = H, len(QUANTILES), gamma
        self.level = np.tile(np.asarray(QUANTILES, dtype=float), (H, 1))
        self.scores = [[deque(maxlen=window) for _ in range(self.K)] for _ in range(H)]
        if init_scores is not None:                       # (N, H, K) scores from the validation period
            for h in range(H):
                for k in range(self.K):
                    self.scores[h][k].extend(init_scores[-window:, h, k].tolist())

    def offsets(self) -> np.ndarray:
        off = np.zeros((self.H, self.K))
        for h in range(self.H):
            for k in range(self.K):
                s = np.asarray(self.scores[h][k])
                off[h, k] = _conformal_quantile(s, float(np.clip(self.level[h, k], 0.0, 1.0))) if len(s) else 0.0
        return off

    def calibrate(self, Q_raw: np.ndarray) -> np.ndarray:
        """Q_raw: (H, K) for one origin."""
        return monotone(Q_raw + self.offsets())

    def update(self, h: int, q_raw_row: np.ndarray, q_cal_row: np.ndarray, y: float) -> None:
        """Feedback for a forecast at horizon h (0-based) now that y is known."""
        for k, tau in enumerate(QUANTILES):
            hit = 1.0 if y <= q_cal_row[k] else 0.0
            self.level[h, k] += self.gamma * (tau - hit)
            self.scores[h][k].append(y - q_raw_row[k])


def aci_stream(y: np.ndarray, origins: np.ndarray, Q_raw: np.ndarray, gamma=0.005, window=1440,
               init_scores: np.ndarray | None = None) -> np.ndarray:
    """Calibrate a whole block of raw forecasts online, minute by minute (no look-ahead).

    origins must be consecutive minutes. Q_raw: (N, H, K). Returns calibrated (N, H, K).
    """
    N, H, _ = Q_raw.shape
    aci = ACI(H, gamma, window, init_scores)
    pos = {int(o): i for i, o in enumerate(origins)}
    out = np.zeros_like(Q_raw)
    for i, t in enumerate(origins):
        for h in range(1, H + 1):
            j = pos.get(int(t) - h)
            if j is not None:
                aci.update(h - 1, Q_raw[j, h - 1], out[j, h - 1], y[t])
        out[i] = aci.calibrate(Q_raw[i])
    return out
