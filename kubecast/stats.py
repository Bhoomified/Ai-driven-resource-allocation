"""Paired statistics for comparing policies (Bhoomi)."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_ci(x, n=2000, level=0.95, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    a = (1 - level) / 2
    return float(np.mean(x)), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_compare(df: pd.DataFrame, metric: str, a: str, b: str, keys=("trace", "seed", "day", "cost_ratio")):
    """Wilcoxon signed-rank test of policy a vs policy b on paired runs."""
    keys = [k for k in keys if k in df.columns]
    pa = df[df["policy"] == a].set_index(keys)[metric]
    pb = df[df["policy"] == b].set_index(keys)[metric]
    j = pa.index.intersection(pb.index)
    diff = (pa.loc[j] - pb.loc[j]).to_numpy()
    if len(diff) < 6 or np.allclose(diff, 0):
        p = np.nan
    else:
        p = float(wilcoxon(diff).pvalue)
    m, lo, hi = bootstrap_ci(diff) if len(diff) else (np.nan, np.nan, np.nan)
    return {"metric": metric, "a": a, "b": b, "n_pairs": len(diff), "mean_diff": m, "ci_low": lo, "ci_high": hi, "p_value": p}
