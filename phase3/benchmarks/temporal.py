"""Paired contiguous-block sensitivity on the independent load balancer trace."""

import numpy as np
import pandas as pd
from phase3.datasets import OUT


def run():
    folder = OUT / "external"
    rows = []
    for steps in (1, 2, 3, 6):
        base = pd.read_parquet(folder / f"zero-shot-MLP-{steps}.parquet")
        for name in ("few-shot", "local"):
            alt = pd.read_parquet(folder / f"{name}-MLP-{steps}.parquet")
            assert alt.target.equals(base.target) and alt.actual.equals(base.actual)
            for minutes in (60, 240, 720):
                g = base.target.dt.floor(f"{minutes}min")
                sums = (
                    pd.DataFrame(
                        {
                            "change": abs(alt.actual - alt.q50)
                            - abs(base.actual - base.q50),
                            "mass": base.actual,
                            "hit": (
                                (alt.actual >= alt.q10) & (alt.actual <= alt.q90)
                            ).astype(int)
                            - (
                                (base.actual >= base.q10) & (base.actual <= base.q90)
                            ).astype(int),
                            "n": 1,
                        }
                    )
                    .groupby(g)
                    .sum()
                )
                idx = np.random.default_rng(42).integers(
                    len(sums), size=(5000, len(sums))
                )
                samples = sums.to_numpy()[idx].sum(1)
                for metric, n, d in [("wape", 0, 1), ("coverage80", 2, 3)]:
                    lo, hi = np.quantile(samples[:, n] / samples[:, d], [0.025, 0.975])
                    rows.append(
                        dict(
                            protocol=name,
                            horizon=steps * 5,
                            block_minutes=minutes,
                            blocks=len(sums),
                            metric=metric,
                            difference=sums.iloc[:, n].sum() / sums.iloc[:, d].sum(),
                            lower=lo,
                            upper=hi,
                        )
                    )
    pd.DataFrame(rows).to_csv(folder / "blocks.csv", index=False)


if __name__ == "__main__":
    run()
