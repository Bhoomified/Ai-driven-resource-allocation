"""Decision rules (Bhoomi): HPA, newsvendor planner, BACC-lite and an oracle."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from kubecast.interfaces import quantile_at


def _clamp(n, obs):
    return int(min(max(n, obs["min"]), obs["max"]))


class DownGuard:
    """Scale down only after `after` consecutive lower plans, one pod at a time."""

    def __init__(self, after=3, step=1):
        self.after, self.step, self.streak = after, step, 0

    def __call__(self, want, current):
        if want < current:
            self.streak += 1
            return current if self.streak < self.after else max(want, current - self.step)
        self.streak = 0
        return want


class HPA:
    """Kubernetes HPA on CPU: desired = ceil(ready * util / target), 10% tolerance, scale-down window."""

    def __init__(self, target=0.7, tolerance=0.1, stabilization=5):
        self.name = f"hpa_{int(target * 100)}"
        self.target, self.tol, self.stab = target, tolerance, stabilization
        self.reset()

    def reset(self):
        self.recent = deque(maxlen=self.stab)

    def decide(self, obs):
        cur, ready = obs["target"], max(obs["ready"], 1)
        util = min(obs["y"] / (ready * obs["mu_s"]), 1.0)
        ratio = util / self.target
        rec = cur if abs(ratio - 1) <= self.tol else math.ceil(ready * ratio)
        rec = _clamp(rec, obs)
        self.recent.append(rec)
        return rec if rec >= cur else max(self.recent)


class Newsvendor:
    """Size for the tau* quantile of the forecast over minutes d..H (maths 5.5 and 5.6), with a reactive floor."""

    def __init__(self, cost_ratio=9.0, down_after=3):
        self.tau = cost_ratio / (1 + cost_ratio)
        self.name = f"newsvendor_tau{self.tau:.2f}"
        self.down_after = down_after
        self.reset()

    def reset(self):
        self.guard = DownGuard(self.down_after)

    def need(self, obs):
        mu = obs["mu"]
        n = math.ceil(obs["y"] / mu)
        Q = obs["forecast"]
        if Q is not None:
            qt = quantile_at(Q, self.tau)                     # (H,)
            n = max(n, math.ceil(float(np.max(qt[obs["d"] - 1 :])) / mu))
        return n

    def decide(self, obs):
        return _clamp(self.guard(self.need(obs), obs["target"]), obs)


class Oracle:
    """Knows the future load exactly. Lower bound on cost for any forecaster."""

    name = "oracle"

    def __init__(self, y, horizon=10, down_after=3):
        self.y, self.H, self.down_after = y, horizon, down_after
        self.reset()

    def reset(self):
        self.guard = DownGuard(self.down_after)

    def decide(self, obs):
        t, mu = obs["t"], obs["mu"]
        fut = self.y[t + obs["d"] : t + self.H + 1]
        n = max(math.ceil(obs["y"] / mu), math.ceil(float(np.max(fut)) / mu) if len(fut) else 0)
        return _clamp(self.guard(n, obs["target"]), obs)


class BACCLite:
    """Simplified reimplementation of the BACC idea (Liu et al., arXiv 2606.20575): calibrate the
    forecast *peak* with a conformal ratio score, and pace the risk level against an SLO
    violation budget. Not the authors' code; call it BACC-lite in every table."""

    name = "bacc_lite"

    def __init__(self, y, budget=0.05, eta=0.01, window=1440, down_after=3):
        self.y, self.budget, self.eta, self.window, self.down_after = y, budget, eta, window, down_after
        self.reset()

    def reset(self):
        self.ratios = deque(maxlen=self.window)
        self.peaks = {}                   # t -> median-forecast peak issued at t
        self.a = self.budget              # risk level, paced against the budget
        self.viol = deque(maxlen=60)
        self.guard = DownGuard(self.down_after)

    def observe_outcome(self, info):
        self.viol.append(1.0 if info["violation"] else 0.0)
        rate = float(np.mean(self.viol))
        self.a = float(np.clip(self.a + self.eta * (self.budget - rate), 0.001, 0.5))

    def decide(self, obs):
        t, mu, d, Q = obs["t"], obs["mu"], obs["d"], obs["forecast"]
        n = math.ceil(obs["y"] / mu)
        if Q is not None:
            H = Q.shape[0]
            s = t - H
            if s in self.peaks:            # the window of that forecast has fully happened
                realized = float(np.max(self.y[s + d : t + 1]))
                self.ratios.append(realized / max(self.peaks.pop(s), 1.0))
            peak = float(np.max(quantile_at(Q, 0.5)[d - 1 :]))
            self.peaks[t] = peak
            mult = float(np.quantile(self.ratios, 1 - self.a)) if len(self.ratios) > 30 else 1.2
            n = max(n, math.ceil(peak * mult / mu))
        return _clamp(self.guard(n, obs["target"]), obs)
