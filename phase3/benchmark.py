import json
import numpy as np
import pandas as pd
from .study import ROOT, OUT, TRAIN
from .control import learn, simulate, POLICIES


def run():
    rows = []
    for app, meta in json.loads((OUT / "data.json").read_text()).items():
        cap = meta["capacity"]
        train = pd.read_csv(ROOT / f"data/processed/{app}.csv").y.values[:TRAIN] / cap
        table = learn(train)
        plain = learn(train, "Q")
        np.save(OUT / app / "plain.npy", plain)
        np.save(OUT / app / "q.npy", table)
        df = pd.read_parquet(OUT / app / "3.parquet")
        for scenario, delay in [("base", 2), ("slow", 5), ("shift", 2)]:
            factor = np.ones(len(df))
            if scenario == "shift":
                factor[len(df) // 2 :] = 2
            load = df.demand.values * factor / cap
            raw = np.load(OUT / app / "3-raw90.npy") / cap
            median, upper = df.q50.values / cap, df.q90.values / cap
            oracle = df.actual.values * np.r_[factor[3:], factor[-3:]] / cap
            for seed in range(5):
                delays = np.random.default_rng(seed).integers(delay, delay + 2, len(df))
                for policy in POLICIES:
                    a = simulate(
                        load,
                        median,
                        oracle
                        if policy == "Oracle"
                        else raw
                        if policy == "Raw90"
                        else upper,
                        policy,
                        delays,
                        plain if policy == "Q" else table,
                    )
                    ready, pending, allocated, target, deficit, change = a.T
                    rows.append(
                        dict(
                            app=app,
                            scenario=scenario,
                            seed=seed,
                            policy=policy,
                            shortage_rate=(deficit > 0).mean(),
                            unmet=deficit.sum() / load.sum(),
                            pod_minutes=allocated.sum(),
                            pending_minutes=pending.sum(),
                            utilization=np.minimum(load, ready).sum() / ready.sum(),
                            excess=np.maximum(0, ready - load).sum(),
                            switches=(change > 0).sum(),
                            movement=change.sum(),
                        )
                    )
                    if scenario == "base" and seed == 0 and policy == "Readiness":
                        df.assign(
                            ready=ready,
                            pending=pending,
                            allocated=allocated,
                            desired=target,
                            deficit=deficit * cap,
                        ).to_csv(OUT / app / "replay.csv", index=False)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "runs.csv", index=False)
    metrics = list(raw.columns[4:])
    paired = raw.groupby(["scenario", "policy", "app"])[metrics].mean()
    paired.groupby(["scenario", "policy"]).mean().sort_values(
        ["scenario", "shortage_rate", "pod_minutes"]
    ).to_csv(OUT / "summary.csv")
    effects = []
    for key, group in paired.groupby(level="scenario"):
        for policy in POLICIES:
            for metric in ["shortage_rate", "pod_minutes"]:
                diff = (
                    group.xs("Readiness", level="policy")[metric]
                    - group.xs(policy, level="policy")[metric]
                ).values
                samples = (
                    np.random.default_rng(42)
                    .choice(diff, (10000, len(diff)))
                    .mean(axis=1)
                )
                lo, hi = np.quantile(samples, [0.025, 0.975])
                effects.append(
                    dict(
                        scenario=key,
                        baseline=policy,
                        metric=metric,
                        difference=diff.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    pd.DataFrame(effects).to_csv(OUT / "effects.csv", index=False)


if __name__ == "__main__":
    run()
