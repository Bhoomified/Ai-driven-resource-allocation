"""Recompute manuscript checks from session aggregates and project evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def point(y, pred):
    e = y - pred
    return dict(
        n=len(e),
        mae=float(abs(e).mean()),
        rmse=float(np.sqrt((e**2).mean())),
        wape=float(abs(e).sum() / abs(y).sum()),
    )


def checks(nasa, alibaba):
    out = {}
    for name, path in (("NASA", nasa), ("Alibaba", alibaba)):
        x = pd.read_csv(path)
        x.index = (
            pd.to_datetime(x.minute_utc, utc=True)
            if name == "NASA"
            else pd.to_datetime(x.timestamp_ms, unit="ms")
        )
        if not x.index.is_monotonic_increasing or not x.index.is_unique:
            raise ValueError("Expected sorted unique minutes")
        y = x.requests if name == "NASA" else x.cpu_utilization
        y = y.asfreq("min")
        block = pd.concat([y, y.shift(1), y.shift(1).rolling(5).mean()], axis=1)
        block = block.iloc[int(0.8 * len(y)) :].dropna()
        out[name] = dict(
            rows=len(x),
            gaps=int(y.isna().sum()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            persistence=point(block.iloc[:, 0], block.iloc[:, 1]),
            mean5=point(block.iloc[:, 0], block.iloc[:, 2]),
        )
    a = pd.read_csv(
        ROOT / "docs/evidence/chronos-app1.csv", parse_dates=["origin"]
    ).set_index("origin")
    y = (
        pd.read_csv(ROOT / "data/processed/azure_app1.csv", parse_dates=["ts"])
        .set_index("ts")
        .y
    )
    np.testing.assert_array_equal(a.actual, y.shift(-10).loc[a.index])
    out["Azure_app1"] = {
        k: point(a.actual, p)
        for k, p in [
            ("Chronos", a["median"]),
            ("persistence", y.loc[a.index]),
            ("day_lag", y.shift(1430).loc[a.index]),
        ]
    }
    out["phase2"] = (
        pd.read_csv(ROOT / "results/phase2/final_calibration.csv")
        .groupby("calib")[["wape", "coverage80", "width80_rel"]]
        .mean()
        .to_dict("index")
    )
    d = pd.read_csv(ROOT / "results/extension/policies.csv")
    out["sim"] = (
        d.groupby("policy")[["shortage_rate", "pod_minutes"]].mean().to_dict("index")
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("nasa", "alibaba"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(checks(args.nasa, args.alibaba), indent=2, allow_nan=False))
