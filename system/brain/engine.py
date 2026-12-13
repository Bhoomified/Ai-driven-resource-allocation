"""KubeCast Brain: the decision engine that runs inside the cluster.

Every minute (one control step) it does Monitor -> Forecast -> Calibrate -> Plan -> Learn:

  Monitor    receive the request count of the last minute (from Prometheus via the operator,
             or from the built-in replay when running the demo)
  Forecast   LightGBM v2 quantile model -> 6 quantiles for each of the next H minutes
  Calibrate  ACI (adaptive conformal) shifts the quantiles so coverage stays honest online
  Plan       newsvendor rule: size for the tau* = r/(1+r) quantile of the peak over minutes d..H,
             never below what the current load needs; scale down slowly (down-guard)
  Learn      Page-Hinkley watches the 1-step error; an alarm schedules a background retrain

The same class drives the live operator and the offline replay, so what the dashboard shows
is exactly what the operator would do.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "models" / "lightgbm" / "src"):
    sys.path.insert(0, str(p))

from kubecast.conformal import ACI  # noqa: E402
from kubecast.drift import PageHinkley  # noqa: E402
from kubecast.interfaces import H, QUANTILES, quantile_at  # noqa: E402

HISTORY = 3 * 1440 + 60          # enough for the 2-days-ago feature


class SeasonalFallback:
    """Used when no trained model is available: yesterday's load at the same minute, +/- spread."""

    def predict_batch(self, y, ts, origins):
        out = []
        for t in origins:
            base = y[max(t - 1440 + 1, 0): max(t - 1440 + 1, 0) + H] if t >= 1440 else np.repeat(y[t], H)
            if len(base) < H:
                base = np.pad(base, (0, H - len(base)), mode="edge")
            out.append(np.stack([base * f for f in (0.85, 1.0, 1.07, 1.15, 1.22, 1.3)], -1))
        return np.asarray(out)


def load_forecaster(model_dir: str | None):
    if model_dir and (Path(model_dir) / "meta.json").exists():
        from lgbm_v2 import LGBMQuantileV2
        return LGBMQuantileV2.load(model_dir), "lightgbm_v2"
    return SeasonalFallback(), "seasonal_fallback"


class Brain:
    def __init__(self, forecaster, capacity_per_pod: float, cost_ratio: float = 9.0, startup_minutes: int = 2,
                 min_pods: int = 1, max_pods: int = 20, aci_gamma: float = 0.005, init_scores=None,
                 ph_delta: float = 0.005, ph_lambda: float = 5.0, down_after: int = 3, name: str = "kubecast",
                 retrain_fn=None):
        self.fc, self.name = forecaster, name
        self.mu = float(capacity_per_pod)
        self.d, self.min, self.max = startup_minutes, min_pods, max_pods
        self.set_cost_ratio(cost_ratio)
        self.aci = ACI(H, aci_gamma, 1440, init_scores)
        self.ph = PageHinkley(ph_delta, ph_lambda)
        self.down_after, self.down_streak = down_after, 0
        self.y, self.ts = deque(maxlen=HISTORY), deque(maxlen=HISTORY)
        self.pending = deque(maxlen=H + 1)       # (raw Q, calibrated Q) for the last H origins
        self.current = min_pods
        self.events = deque(maxlen=200)
        self.retrain_fn, self.retraining, self.retrains = retrain_fn, False, 0
        self.last = {}

    # --- configuration ---------------------------------------------------------------
    def set_cost_ratio(self, r: float):
        self.r = float(r)
        self.tau = self.r / (1 + self.r)

    def log(self, kind, msg, t=None):
        self.events.append({"t": t, "kind": kind, "msg": msg, "wall": time.time()})

    # --- one control step ------------------------------------------------------------
    def step(self, ts, requests: float, current_pods: int | None = None) -> dict:
        ts = pd.Timestamp(ts)
        if current_pods is not None:
            self.current = int(current_pods)
        # Learn from the outcome of earlier forecasts (delayed feedback, h minutes later)
        for h, (Qr, Qc) in enumerate(reversed(self.pending), start=1):
            if h <= H:
                self.aci.update(h - 1, Qr[h - 1], Qc[h - 1], requests)
        if self.pending:
            q50_prev = self.pending[-1][1][0, QUANTILES.index(0.5)]
            err = abs(math.log1p(requests) - math.log1p(max(q50_prev, 0)))
            if self.ph.update(err):
                self.log("drift", f"Page-Hinkley alarm (1-step log error {err:.3f}); retrain scheduled", str(ts))
                self.ph.reset()
                self._retrain()
        self.y.append(float(requests)); self.ts.append(ts)

        y = np.asarray(self.y); tsi = pd.DatetimeIndex(list(self.ts))
        Qc = None
        if len(y) >= 61:
            Qr = self.fc.predict_batch(y, tsi, np.array([len(y) - 1]))[0]
            Qc = self.aci.calibrate(Qr)
            self.pending.append((Qr, Qc))

        # Plan: newsvendor sizing with a reactive floor and a down-guard
        need = math.ceil(requests / self.mu)
        if Qc is not None:
            qt = quantile_at(Qc, self.tau)
            need = max(need, math.ceil(float(np.max(qt[self.d - 1:])) / self.mu))
        want = min(max(need, self.min), self.max)
        if want < self.current:
            self.down_streak += 1
            want = self.current if self.down_streak < self.down_after else max(want, self.current - 1)
        else:
            self.down_streak = 0
        if want != self.current:
            self.log("scale", f"{self.current} -> {want} pods (tau={self.tau:.2f})", str(ts))
        self.current = want
        self.last = {
            "ts": str(ts), "requests": float(requests), "desired": int(want), "tau": self.tau, "cost_ratio": self.r,
            "forecast": None if Qc is None else {f"q{int(q * 100)}": Qc[:, i].round(1).tolist() for i, q in enumerate(QUANTILES)},
            "aci_level_q90": float(self.aci.level[:, QUANTILES.index(0.9)].mean()),
            "retraining": self.retraining, "retrains": self.retrains,
        }
        return self.last

    def _retrain(self):
        if self.retrain_fn is None or self.retraining or len(self.y) < 3 * 1440:
            return
        self.retraining = True
        y, ts = np.asarray(self.y), pd.DatetimeIndex(list(self.ts))

        def work():
            try:
                hold = 360                                   # last 6 h are kept out of training and used to judge
                new = self.retrain_fn(y[:-hold], ts[:-hold])
                if new is None:
                    return
                o = np.arange(len(y) - hold, len(y) - H - 1)
                Y = y[o[:, None] + np.arange(1, H + 1)[None, :]]
                def loss(m):
                    Q = m.predict_batch(y, ts, o)
                    return float(np.mean([np.mean(np.maximum(t * (Y - Q[..., k]), (t - 1) * (Y - Q[..., k]))) for k, t in enumerate(QUANTILES)]))
                old_l, new_l = loss(self.fc), loss(new)
                if new_l < old_l:
                    self.fc = new
                    self.retrains += 1
                    self.log("retrain", f"retrained model accepted (holdout pinball {old_l:.1f} -> {new_l:.1f})")
                else:
                    self.log("retrain", f"retrained model rejected (holdout pinball {new_l:.1f} >= {old_l:.1f}); keeping ACI-calibrated model")
            except Exception as exc:
                self.log("retrain", f"retrain failed: {exc}")
            finally:
                self.retraining = False
        threading.Thread(target=work, daemon=True).start()
