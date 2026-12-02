"""RQ2 (Sneha): can a calibrated zero-shot model scale a brand-new service?

A test trace is cut at the start of its test period and treated as a new
service: the forecasters see no history before that point. We score the first
`hours` hours, hour by hour, for every forecaster with and without online
calibration (ACI starting with no scores at all).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kubecast.conformal import aci_stream
from kubecast.interfaces import QUANTILES
from kubecast.metrics import actuals, coverage, pinball


def coldstart_eval(y, ts, start, forecasters: dict, hours=6, min_ctx=10, gamma=0.02, window=1440):
    """forecasters: name -> object with predict_batch. Returns a per-hour metrics table."""
    H = 10
    yc, tc = y[start:], ts[start:]
    origins = np.arange(min_ctx, hours * 60)
    Y = actuals(yc, origins, H)
    i10, i50, i90 = (QUANTILES.index(q) for q in (0.1, 0.5, 0.9))
    rows = []
    for name, f in forecasters.items():
        raw = f.predict_batch(yc, tc, origins)
        for variant, Q in (("raw", raw), ("aci", aci_stream(yc, origins, raw, gamma=gamma, window=window))):
            for hr in range(hours):
                m = (origins >= hr * 60) & (origins < (hr + 1) * 60)
                if not m.any():
                    continue
                y_, q_ = Y[m], Q[m]
                rows.append({
                    "forecaster": name, "variant": variant, "hour": hr + 1,
                    "coverage80": coverage(y_, q_[..., i10], q_[..., i90]),
                    "under_p90": float(np.nanmean(q_[..., i90] < y_)),
                    "mae": float(np.nanmean(np.abs(y_ - q_[..., i50]))),
                    "pinball_avg": float(np.mean([pinball(y_, q_[..., k], t) for k, t in enumerate(QUANTILES)])),
                })
    return pd.DataFrame(rows)
