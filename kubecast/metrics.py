"""Forecast metrics. All inputs in request counts."""

import numpy as np
import pandas as pd

from .interfaces import QUANTILES


def pinball(y, q, tau):
    d = np.asarray(y) - np.asarray(q)
    return float(np.nanmean(np.maximum(tau * d, (tau - 1) * d)))


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(np.nanmean((y >= lo) & (y <= hi)))


def forecast_report(model: str, trace: str, Y: np.ndarray, Q: np.ndarray, train_s=np.nan, infer_ms=np.nan) -> list[dict]:
    """Rows for the standard metrics.csv. Y: (N, H) actuals, Q: (N, H, len(QUANTILES))."""
    i10, i50, i90 = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)
    rows = []
    for name, sl in [("all", slice(None)), ("1", slice(0, 1)), ("5", slice(4, 5)), (str(Y.shape[1]), slice(-1, None))]:
        y, q = Y[:, sl], Q[:, sl, :]
        err = y - q[..., i50]
        rows.append({
            "model": model, "trace": trace, "horizon": name,
            "mae": float(np.nanmean(np.abs(err))),
            "rmse": float(np.sqrt(np.nanmean(err ** 2))),
            "wape": float(np.nansum(np.abs(err)) / max(np.nansum(np.abs(y)), 1e-9)),
            "coverage80": coverage(y, q[..., i10], q[..., i90]),
            "width80": float(np.nanmean(q[..., i90] - q[..., i10])),
            "under_p90": float(np.nanmean(q[..., i90] < y)),
            "pinball_avg": float(np.mean([pinball(y, q[..., k], tau) for k, tau in enumerate(QUANTILES)])),
            "train_seconds": train_s, "infer_ms": infer_ms,
        })
    return rows


def actuals(y: np.ndarray, origins: np.ndarray, H: int) -> np.ndarray:
    idx = origins[:, None] + np.arange(1, H + 1)[None, :]
    return np.where(idx < len(y), y[np.minimum(idx, len(y) - 1)], np.nan)


def append_metrics(rows: list[dict], path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    try:
        old = pd.read_csv(path)
        df = pd.concat([old, df]).drop_duplicates(subset=["model", "trace", "horizon"], keep="last")
    except FileNotFoundError:
        pass
    df.to_csv(path, index=False)
    return df
