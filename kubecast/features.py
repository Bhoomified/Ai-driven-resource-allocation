"""Features for the tabular model (LightGBM) and windows for the sequence model (GRU).

Both work on load *relative to the recent level* (mean of the last 60 minutes),
so a model trained on a quiet app or a quiet week still makes sense on a busy one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 29, 59]
DAY = 1440


def level(y: np.ndarray, k: int = 60) -> np.ndarray:
    """Mean of the last k minutes up to and including t (never below 1)."""
    c = np.concatenate([[0.0], np.cumsum(y, dtype=float)])
    t = np.arange(len(y))
    lo = np.maximum(t + 1 - k, 0)
    return np.maximum((c[t + 1] - c[lo]) / (t + 1 - lo), 1.0)


def _rolling(y, k, fn):
    return getattr(pd.Series(y).rolling(k, min_periods=1), fn)().to_numpy()


def origin_features(y: np.ndarray, ts: pd.DatetimeIndex) -> pd.DataFrame:
    """Features known at time t (same for every horizon)."""
    lev = level(y)
    f = {}
    for k in LAGS:
        f[f"lag{k}"] = np.concatenate([np.full(k, np.nan), y[: len(y) - k]]) / lev
    for k in (15, 60):
        f[f"std{k}"] = _rolling(y, k, "std") / lev
        f[f"max{k}"] = _rolling(y, k, "max") / lev
    f["trend15"] = (_rolling(y, 15, "mean") - _rolling(y, 60, "mean")) / lev
    f["log_level"] = np.log1p(lev)
    return pd.DataFrame(f)


def long_format(y: np.ndarray, ts: pd.DatetimeIndex, origins: np.ndarray, horizon: int):
    """One row per (origin t, horizon h). Returns X, target ratio y[t+h]/level[t], level[t] per row."""
    base = origin_features(y, ts).iloc[origins].reset_index(drop=True)
    lev = level(y)[origins]
    mod = (ts.hour * 60 + ts.minute).to_numpy()
    rows = []
    for h in range(1, horizon + 1):
        X = base.copy()
        X["h"] = h
        tgt_idx = origins + h
        m = mod[np.minimum(tgt_idx, len(y) - 1)]
        X["mod_sin"] = np.sin(2 * np.pi * m / DAY)
        X["mod_cos"] = np.cos(2 * np.pi * m / DAY)
        X["dow"] = (np.minimum(tgt_idx, len(y) - 1) // DAY) % 7
        yday = tgt_idx - DAY
        X["same_min_yday"] = np.where(yday >= 0, y[np.clip(yday, 0, len(y) - 1)], np.nan) / lev
        X["_t"], X["_h"] = origins, h
        rows.append(X)
    X = pd.concat(rows, ignore_index=True)
    t, h = X.pop("_t").to_numpy(), X.pop("_h").to_numpy()
    tgt = t + h
    lev_rows = lev[np.searchsorted(origins, t)]          # origins are sorted
    target = np.where(tgt < len(y), y[np.minimum(tgt, len(y) - 1)], np.nan) / lev_rows
    return X, target, lev_rows, t, h


def seq_windows(y: np.ndarray, ts: pd.DatetimeIndex, origins: np.ndarray, window: int, horizon: int):
    """Sequence inputs for the GRU.

    x: (N, window, 3)  log ratio to level, minute-of-day sin, cos
    target: (N, horizon) log1p(y[t+h]) - log1p(level[t])
    """
    lev = level(y)
    ly = np.log1p(y)
    mod = (ts.hour * 60 + ts.minute).to_numpy()
    s, c = np.sin(2 * np.pi * mod / DAY), np.cos(2 * np.pi * mod / DAY)
    idx = origins[:, None] + np.arange(-window + 1, 1)[None, :]
    idx = np.clip(idx, 0, len(y) - 1)
    base = np.log1p(lev[origins])[:, None]
    x = np.stack([ly[idx] - base, s[idx], c[idx]], axis=-1).astype(np.float32)
    tgt_idx = origins[:, None] + np.arange(1, horizon + 1)[None, :]
    valid = tgt_idx < len(y)
    target = np.where(valid, ly[np.minimum(tgt_idx, len(y) - 1)], np.nan) - base
    return x, target.astype(np.float32), base[:, 0]
