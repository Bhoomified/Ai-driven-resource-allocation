"""Cluster simulator (Bhoomi). One step = one minute of a real trace.

Physics, kept deliberately simple and explicit:
  * a pod asked for at minute t is ready at t + d (+ a seeded random 0..jitter extra minutes)
  * each pod is an M/M/1 queue. With utilisation u = lam / mu_s and k = slo_ms / service_ms,
        P(response time > slo) = exp(-(mu_s - lam) * t_slo) = exp(-k * (1 - u))
  * the SLO-safe utilisation is u* = 1 - ln(1/eps) / k (0.70 for the default settings), and
    mu_safe = u* * mu_s is the load one pod can take while at most eps of its requests are
    slower than the SLO (maths section 5.7). A minute violates the SLO when the share of slow
    requests is above eps
  * mu_safe is chosen per trace so that the test-period peak needs about target_peak_pods pods
  * cost per minute = c_o * pods_billed + c_u * slow_requests, with c_o = 1 (one pod-minute)
    and c_u = r / mu_safe, so r = c_u / c_o in "capacity units" and tau* = r / (1 + r)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


class ClusterEnv:
    def __init__(self, y: np.ndarray, cfg: dict, mu_safe: float, cost_ratio: float | None = 9.0,
                 forecasts: dict | None = None, seed: int = 0):
        s = cfg["sim"]
        self.y = y
        self.d, self.jitter = s["startup_minutes"], s["startup_jitter"]
        self.eps = s["slo_eps"]
        self.k = s["slo_ms"] / s["service_ms"]
        self.u_safe = 1 - math.log(1 / self.eps) / self.k
        if self.u_safe <= 0:
            raise ValueError("slo_ms / service_ms too small for this slo_eps")
        self.mu_safe = mu_safe
        self.mu_s = mu_safe / self.u_safe
        self.min_pods, self.max_pods = s["min_pods"], s["max_pods"]
        self.r = cost_ratio
        self.c_u = None if cost_ratio is None else cost_ratio / mu_safe
        self.forecasts = forecasts or {}
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def mu_for_trace(y_test: np.ndarray, target_peak_pods: int) -> float:
        return float(np.quantile(y_test, 0.99)) / target_peak_pods

    def reset(self, start: int):
        self.t = start
        self.ready = max(self.min_pods, math.ceil(self.y[start] / self.mu_safe))
        self.pending: list[int] = []
        self.target = self.ready
        return self.observe()

    def billed(self):
        return self.ready + len(self.pending)

    def observe(self) -> dict:
        return {"t": self.t, "y": float(self.y[self.t]), "ready": self.ready, "pending": len(self.pending),
                "billed": self.billed(), "target": self.target, "mu": self.mu_safe, "mu_s": self.mu_s,
                "d": self.d, "forecast": self.forecasts.get(self.t), "min": self.min_pods, "max": self.max_pods}

    def _slow_share(self, y, ready):
        if y <= 0:
            return 0.0
        if ready <= 0:
            return 1.0
        u = y / (ready * self.mu_s)
        if u >= 1:
            return 1.0
        return math.exp(-self.k * (1 - u))

    def step(self, new_target: int):
        new_target = int(min(max(new_target, self.min_pods), self.max_pods))
        changed = new_target != self.target
        billed = self.billed()
        if new_target > billed:
            for _ in range(new_target - billed):
                self.pending.append(self.t + self.d + int(self.rng.integers(0, self.jitter + 1)))
        elif new_target < billed:
            drop = billed - new_target
            while drop and self.pending:
                self.pending.pop()
                drop -= 1
            self.ready -= drop
        self.target = new_target
        # advance one minute
        self.t += 1
        self.ready += sum(1 for r in self.pending if r <= self.t)
        self.pending = [r for r in self.pending if r > self.t]
        y = float(self.y[self.t])
        share = self._slow_share(y, self.ready)
        slow = y * share
        info = {"t": self.t, "y": y, "ready": self.ready, "billed": self.billed(), "slow": slow,
                "violation": bool(share > self.eps and y > 0), "changed": changed}
        cost = None if self.c_u is None else self.billed() + self.c_u * slow
        return self.observe(), cost, info


def run_policy(env: ClusterEnv, policy, start: int, stop: int) -> pd.DataFrame:
    obs = env.reset(start)
    if hasattr(policy, "reset"):
        policy.reset()
    rows = []
    for _ in range(start, stop - 1):
        a = policy.decide(obs)
        obs, cost, info = env.step(a)
        if hasattr(policy, "observe_outcome"):
            policy.observe_outcome(info)
        rows.append({**info, "cost": cost})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, **labels) -> dict:
    busy = df["y"] > 0
    return {
        **labels,
        "slo_violation_pct": 100 * df.loc[busy, "violation"].mean(),
        "slow_request_pct": 100 * df["slow"].sum() / max(df["y"].sum(), 1),
        "avg_pods": df["billed"].mean(),
        "pod_hours": df["billed"].sum() / 60,
        "scaling_events": int(df["changed"].sum()),
        "total_cost": df["cost"].sum(),
    }
