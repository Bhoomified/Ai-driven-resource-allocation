"""Controlled stress replay. All service and readiness outcomes here are simulated."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from phase3.capacity import guard
from phase3.control import learn, simulate
from phase3.forecasting import series
from phase3.datasets import OUT
from phase3.study import TRAIN, TEST


def path_bound(y, one, five):
    # At t the score for t-5 has just matured, including both endpoints.
    err = np.maximum(y[1 : len(one) + 1] - one, y[5 : len(one) + 5] - five)
    correction = (
        pd.Series(err).rolling(180, min_periods=30).quantile(0.9).shift(5).fillna(0)
    )
    return np.maximum(one, five) + correction.clip(lower=0).values


def run():
    profiles = pd.read_csv(OUT / "profiles.csv")
    profile = profiles.query("workers==1 and rps==160").set_index("service")
    limits = pd.read_csv(OUT / "capacity.csv").query("workers==1")
    results = []
    for work in [
        "azure_app0",
        "azure_app1",
        "azure_app2",
        "azure_app3",
        "azure_app4",
        "azure2021_all",
    ]:
        data = series(work)
        one, five = [
            pd.read_parquet(OUT / f"checkpoints/within-{work}-{h}.parquet")
            for h in (1, 5)
        ]
        n = len(five)
        y = data[TEST:]
        a = one.Adaptive_q90.values[:n]
        b = five.Adaptive_q90.values
        band = path_bound(y, a, b)
        fixed = path_bound(y, one.LightGBM_q90.values[:n], five.LightGBM_q90.values)
        # Identical synthetic intensity for all services. Scale from training only.
        intensity = 1800 / max(1, np.quantile(data[:TRAIN], 0.99))
        table = {p: learn(data[:TRAIN] * intensity / 400, p) for p in ("Q", "SafeQ")}
        for row in limits.itertuples():
            # Half-utilization serial handler proxy capped at the highest passing rate.
            capacity = min(
                row.highest_passing_rps,
                500 / profile.loc[row.service, "operation_p95_ms"],
            )
            real = np.full(n, capacity, dtype=float)
            real[n // 2 : 3 * n // 4] *= 0.65
            estimates = [capacity]
            for observed in real[:-1]:
                estimates.append(guard(1, 1, 0, estimates[-1], observed)[1])
            scale = intensity / real
            load = y[:n] * scale
            full = band * intensity / estimates
            variants = {
                "Static": b * scale,
                "HPA-proxy": b * scale,
                "Reactive": b * scale,
                "Upper": five.LightGBM_q90.values * intensity / capacity,
                "Readiness": five.LightGBM_q90.values * intensity / capacity,
                "Q": b * intensity / capacity,
                "SafeQ": b * intensity / capacity,
                "Oracle": y[5:] * intensity / estimates,
                "Full": full,
                "No correction": np.maximum(a, b) * intensity / estimates,
                "No adaptation": band * intensity / capacity,
                "Universal": band * intensity / 400,
                "Fixed model": fixed * intensity / estimates,
                "No hold": full,
            }
            for seed in range(5):
                delay = np.random.default_rng(seed).integers(2, 6, n)
                for label, high in variants.items():
                    policy = (
                        "Upper"
                        if label == "No hold"
                        else label
                        if label
                        in (
                            "Static",
                            "HPA-proxy",
                            "Reactive",
                            "Upper",
                            "Q",
                            "SafeQ",
                            "Oracle",
                        )
                        else "Readiness"
                    )
                    stats = simulate(
                        load,
                        five.Adaptive_q50.values * intensity / capacity,
                        high,
                        policy,
                        delay,
                        table.get(label),
                    )
                    short = stats[:, 4]
                    results.append(
                        dict(
                            workload=work,
                            service=row.service,
                            capacity_rps=capacity,
                            seed=seed,
                            policy=label,
                            shortage_rate=np.mean(short > 0),
                            unmet=np.sum(short / scale) / y[:n].sum(),
                            pod_minutes=stats[:, 2].sum(),
                            moves=stats[:, 5].sum(),
                            joint_coverage=np.mean(
                                (y[1 : n + 1] <= band) & (y[5:] <= band)
                            ),
                        )
                    )
    df = pd.DataFrame(results)
    df.to_csv(OUT / "policies.csv", index=False)
    grouped = df.groupby(["workload", "policy"])[
        ["shortage_rate", "pod_minutes"]
    ].mean()
    paired = []
    for metric in grouped.columns:
        wide = grouped[metric].unstack()
        for name in wide.columns.drop("Full"):
            diff = (wide.Full - wide[name]).values
            draws = (
                np.random.default_rng(42).choice(diff, (10000, len(diff))).mean(axis=1)
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            paired.append(
                dict(
                    metric=metric,
                    baseline=name,
                    difference=diff.mean(),
                    lower=lo,
                    upper=hi,
                    p=wilcoxon(diff).pvalue if np.any(diff) else 1.0,
                )
            )
    pairs = pd.DataFrame(paired)
    pairs["holm"] = multipletests(pairs.p, method="holm")[1]
    pairs.to_csv(OUT / "paired.csv", index=False)


if __name__ == "__main__":
    run()
