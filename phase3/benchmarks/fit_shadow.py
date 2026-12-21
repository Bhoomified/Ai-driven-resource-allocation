"""Fit compact normalized ridge models from days 1-9 and calibrate on 10-11."""

import json
import numpy as np
import pandas as pd
from phase3.datasets import ROOT


def fit():
    models = {}
    for h in (1, 5):

        def batch(lo, hi):
            pairs = []
            for i in range(5):
                y = pd.read_csv(ROOT / f"data/processed/azure_app{i}.csv").y.to_numpy()
                t = np.arange(max(11, lo), hi - h)
                x = y[t[:, None] + np.arange(-11, 1)]
                scale = np.maximum(x.mean(axis=1), 1.0)
                pairs.append(
                    np.column_stack(
                        (x / scale[:, None], np.ones(len(t)), y[t + h] / scale)
                    )
                )
            d = np.vstack(pairs)
            return d[:, :-1], d[:, -1]

        x, y = batch(0, 12960)
        weight = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
        v, a = batch(12960, 15840)
        models[h] = dict(
            weights=weight.tolist(),
            offset=float(np.quantile(a - v @ weight, 0.9)),
            n_train=len(y),
            n_cal=len(a),
        )
    (ROOT / "phase3/shadow.json").write_text(json.dumps(models, indent=2) + "\n")


if __name__ == "__main__":
    fit()
