"""RQ1 (Sanket): does retraining add value beyond online recalibration?

Streams through the test period one minute at a time and compares four variants:
    static       split-conformal offsets from validation, never updated
    aci          offsets updated online with adaptive conformal inference
    retrain      Page-Hinkley alarm -> retrain on the last days, refit split conformal
    aci_retrain  both
Each variant produces calibrated forecasts for every test minute.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kubecast.conformal import ACI, OneSidedConformal
from kubecast.drift import PageHinkley
from kubecast.interfaces import QUANTILES
from kubecast.metrics import actuals

VARIANTS = ["static", "aci", "retrain", "aci_retrain"]


def stream(model_cls, base_model, y, ts, test_rng, Q_val_raw, Y_val, cfg, variant, block=60):
    H = Q_val_raw.shape[1]
    start, stop = test_rng[0], test_rng[1] - H
    use_aci = variant in ("aci", "aci_retrain")
    use_retrain = variant in ("retrain", "aci_retrain")
    c, d = cfg["conformal"], cfg["drift"]

    model = base_model
    split = OneSidedConformal().fit(Q_val_raw, Y_val)
    aci = ACI(H, c["aci_gamma"], c["aci_window"], init_scores=Y_val[..., None] - Q_val_raw)
    ph = PageHinkley(d["ph_delta"], d["ph_lambda"])
    i50 = QUANTILES.index(0.5)

    raw, cal = {}, {}
    events = []
    last_retrain = -10**9
    t = start
    pending = None
    while t < stop:
        if t not in raw:
            origins = np.arange(t, min(t + block, stop))
            Qb = model.predict_batch(y, ts, origins)
            for i, o in enumerate(origins):
                raw[o] = Qb[i]
        # feedback for forecasts that target minute t
        for h in range(1, H + 1):
            o = t - h
            if o in cal and use_aci:
                aci.update(h - 1, raw[o][h - 1], cal[o][h - 1], y[t])
        cal[t] = aci.calibrate(raw[t]) if use_aci else split.apply(raw[t][None])[0]

        # drift statistic: one-step error of the median, in log space
        if (t - 1) in raw:
            score = abs(np.log1p(y[t]) - np.log1p(raw[t - 1][0, i50]))
            alarm = ph.update(score)
            if use_retrain and alarm and pending is None and t - last_retrain >= d["min_gap"]:
                pending = t
                events.append({"t": int(t), "event": "drift_alarm"})
        if pending is not None:
            lo = max(0, t + 1 - d["retrain_days"] * 1440)
            cut = lo + int((t + 1 - lo) * 0.8)
            model = model_cls(base_model.params, H).fit(y, ts, (lo, cut), (cut, t + 1))
            vo = np.arange(max(cut, 60), t + 1 - H)
            if len(vo) > 50:
                Qv = model.predict_batch(y, ts, vo)
                Yv = actuals(y, vo, H)
                split = OneSidedConformal().fit(Qv, Yv)
            raw = {k: v for k, v in raw.items() if k <= t}   # later forecasts come from the new model
            ph.reset()
            last_retrain = t
            pending = None
            events.append({"t": int(t), "event": "retrained"})
        t += 1
    origins = np.arange(start, stop)
    return origins, np.stack([cal[o] for o in origins]), events


def rolling_coverage(y, origins, Q, h=0, window=120):
    i10, i90 = QUANTILES.index(0.1), QUANTILES.index(0.9)
    target = y[origins + h + 1]
    inside = (target >= Q[:, h, i10]) & (target <= Q[:, h, i90])
    return pd.Series(inside.astype(float)).rolling(window, min_periods=window // 2).mean().to_numpy()


def recovery_minutes(cov: np.ndarray, shift_pos: int, threshold=0.7, hold=60):
    """Minutes after the shift until rolling coverage stays >= threshold for `hold` minutes."""
    ok = np.nan_to_num(cov[shift_pos:], nan=0) >= threshold
    run = 0
    for i, v in enumerate(ok):
        run = run + 1 if v else 0
        if run >= hold:
            return i - hold + 1
    return np.nan
