"""Running every policy on every trace, day, seed and cost ratio (Bhoomi)."""

from __future__ import annotations

import pandas as pd

from .sim import ClusterEnv, run_policy, summarize


def forecasts_dict(origins, Q):
    return {int(t): Q[i] for i, t in enumerate(origins)}


def run_grid(y, test_rng, fc, policy_factories: dict, cfg, trace: str, forecaster: str, extra_labels=None) -> pd.DataFrame:
    """policy_factories: name -> callable(cost_ratio, seed) -> policy. Runs each test day separately."""
    s = cfg["sim"]
    mu = ClusterEnv.mu_for_trace(y[test_rng[0] : test_rng[1]], s["target_peak_pods"])
    days = [(d, min(d + 1440, test_rng[1] - 11)) for d in range(test_rng[0], test_rng[1] - 11, 1440)]
    rows = []
    for r in s["cost_ratios"]:
        for seed in s["seeds"]:
            for k, (a, b) in enumerate(days):
                if b - a < 120:
                    continue
                for pname, make in policy_factories.items():
                    env = ClusterEnv(y, cfg, mu, r, fc, seed)
                    df = run_policy(env, make(r, seed), a, b)
                    rows.append(summarize(df, trace=trace, forecaster=forecaster, policy=pname,
                                          cost_ratio=r, seed=seed, day=k, **(extra_labels or {})))
    return pd.DataFrame(rows)
