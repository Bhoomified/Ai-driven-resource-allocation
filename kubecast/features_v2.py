"""Phase 2 features: configurable feature sets and target transforms for the tabular model.

Feature sets are cumulative, so each step of the ablation adds one idea:

    lags      last 10 minutes (lag0..lag9) relative to the recent level
    roll      + older lags (15, 30, 60 min ago), rolling std/max, short trend
    cal       + calendar of the *target* minute (sin/cos minute of day, day of week)
    yday      + same minute yesterday (seasonality)                       = Phase 1 set
    v2        + new in Phase 2: EWMAs, smoothed yesterday window, yesterday scaled by
                today's growth, 2-days-ago, rolling p90, differences, level ratios

Targets (all are monotone transforms, so quantiles stay quantiles):
    ratio     y[t+h] / level[t]                       (Phase 1)
    log       log1p(y[t+h]) - log1p(level[t])
    raw       y[t+h]                                  (per-app models only)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 1440
FSETS = ["lags", "roll", "cal", "yday", "v2"]


def level(y: np.ndarray, k: int = 60) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(y, dtype=float)])
    t = np.arange(len(y))
    lo = np.maximum(t + 1 - k, 0)
    return np.maximum((c[t + 1] - c[lo]) / (t + 1 - lo), 1.0)


def _shift(a, k):
    if k <= 0:
        return a.copy()
    if k >= len(a):
        return np.full(len(a), np.nan)
    return np.concatenate([np.full(k, np.nan), a[:-k]])


def _roll(y, k, fn, q=None):
    r = pd.Series(y).rolling(k, min_periods=1)
    return (r.quantile(q) if fn == "quantile" else getattr(r, fn)()).to_numpy()


def _upto(name, fset):
    return FSETS.index(fset) >= FSETS.index(name)


def origin_block(y: np.ndarray, fset: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Features known at the origin t (shared by every horizon). Returns (frame over all t, level)."""
    lev = level(y)
    f = {}
    for k in range(10):
        f[f"lag{k}"] = _shift(y, k) / lev
    if _upto("roll", fset):
        for k in (14, 29, 59):
            f[f"lag{k}"] = _shift(y, k) / lev
        for k in (15, 60):
            f[f"std{k}"] = _roll(y, k, "std") / lev
            f[f"max{k}"] = _roll(y, k, "max") / lev
        f["trend15"] = (_roll(y, 15, "mean") - _roll(y, 60, "mean")) / lev
        f["log_level"] = np.log1p(lev)
    if _upto("v2", fset):
        s = pd.Series(y)
        for a in (0.1, 0.3):
            f[f"ewm{int(a * 10)}"] = s.ewm(alpha=a, adjust=False).mean().to_numpy() / lev
        f["p90_60"] = _roll(y, 60, "quantile", 0.9) / lev
        f["diff1"] = (y - _shift(y, 1)) / lev
        f["diff5"] = (y - _shift(y, 5)) / lev
        f["lev15_60"] = level(y, 15) / lev
        f["lev60_day"] = lev / level(y, DAY)
        f["growth_vs_yday"] = lev / np.maximum(_shift(lev, DAY), 1.0)
        f["spikes60"] = _roll((y > 1.5 * lev).astype(float), 60, "sum")
    return pd.DataFrame(f), lev


def long_format_v2(y, ts, origins, horizon, fset="v2", target="ratio"):
    """One row per (origin, h). Returns X, target, scale info (lev per row), t, h."""
    origins = np.asarray(origins)
    block, lev_all = origin_block(y, fset)
    base = block.iloc[origins].reset_index(drop=True)
    lev = lev_all[origins]
    n = len(y)
    mod = (ts.hour * 60 + ts.minute).to_numpy()
    ysm = None
    if _upto("v2", fset):
        ysm = _roll(y, 11, "mean")              # centred later by shifting 5 minutes
    rows = []
    for h in range(1, horizon + 1):
        X = base.copy()
        X["h"] = h
        ti = np.minimum(origins + h, n - 1)
        if _upto("cal", fset):
            m = mod[ti]
            X["mod_sin"] = np.sin(2 * np.pi * m / DAY)
            X["mod_cos"] = np.cos(2 * np.pi * m / DAY)
            X["dow"] = ts.dayofweek.to_numpy()[ti]          # calendar day of week (0 = Monday)
        if _upto("yday", fset):
            yd = ti - DAY
            X["same_min_yday"] = np.where(yd >= 0, y[np.clip(yd, 0, n - 1)], np.nan) / lev
        if _upto("v2", fset):
            yd = ti - DAY
            X["yday_win11"] = np.where(yd >= 5, ysm[np.clip(yd + 5, 0, n - 1)], np.nan) / lev
            X["yday_scaled"] = X["same_min_yday"] * base["growth_vs_yday"]
            d2 = ti - 2 * DAY
            X["same_min_2d"] = np.where(d2 >= 0, y[np.clip(d2, 0, n - 1)], np.nan) / lev
            X["hour"] = (mod[ti] // 60)
        rows.append(X)
    X = pd.concat(rows, ignore_index=True)
    t = np.tile(origins, horizon)
    hh = np.repeat(np.arange(1, horizon + 1), len(origins))
    lev_rows = np.tile(lev, horizon)
    tg = t + hh
    yt = np.where(tg < n, y[np.minimum(tg, n - 1)], np.nan)
    if target == "ratio":
        tgt = yt / lev_rows
    elif target == "log":
        tgt = np.log1p(yt) - np.log1p(lev_rows)
    elif target == "raw":
        tgt = yt
    else:
        raise ValueError(target)
    return X, tgt, lev_rows, t, hh


def inverse_target(pred, lev_rows, target):
    if target == "ratio":
        return pred * lev_rows
    if target == "log":
        return np.expm1(pred + np.log1p(lev_rows))
    return pred
