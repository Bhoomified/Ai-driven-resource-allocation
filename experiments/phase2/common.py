"""Shared helpers for the Phase 2 experiments (real Azure Functions 2019 data)."""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for sub in ("models/lightgbm/src", "models/gru/src", "models/chronos/src", "models/qlearning/src"):
    sys.path.insert(0, str(ROOT / sub))

from kubecast.config import load_config
from kubecast.io import load_trace, splits
from kubecast.interfaces import H, QUANTILES
from kubecast.metrics import actuals
from kubecast.conformal import OneSidedConformal, aci_stream

CFG = load_config()
APPS = [f"azure_app{i}" for i in range(5)]
EXTRA = [f"azure_extra{i:02d}" for i in range(20)]
OUT = ROOT / "results" / "phase2"; OUT.mkdir(parents=True, exist_ok=True)
I10, I50, I90 = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)


def get(name):
    y, ts = load_trace(name, ROOT / "data" / "processed")
    return y, ts, splits(name, ts, CFG)


def origins(rng):
    return np.arange(max(rng[0], 60), rng[1] - H)


def scores(Y, Q):
    """Scale-free metrics so apps of very different size can be averaged."""
    ok = ~np.isnan(Y)
    sy = np.nansum(np.abs(Y))
    wql = np.mean([2 * np.nansum(np.where(ok, np.maximum(t * (Y - Q[..., k]), (t - 1) * (Y - Q[..., k])), 0)) / sy
                   for k, t in enumerate(QUANTILES)])
    return {"wql": float(wql),
            "wape": float(np.nansum(np.abs(Y - Q[..., I50])) / sy),
            "coverage80": float(np.nanmean((Y >= Q[..., I10]) & (Y <= Q[..., I90]))),
            "width80_rel": float(np.nanmean(Q[..., I90] - Q[..., I10]) / np.nanmean(Y)),
            "under_p90": float(np.nanmean(Y > Q[..., I90])),
            "under_p98": float(np.nanmean(Y > Q[..., -1]))}


def evaluate(model, name, y, ts, sp, label, calib=("raw", "split")):
    """Score a fitted model on the test days, raw and calibrated on the validation days."""
    vo, to = origins(sp["val"]), origins(sp["test"])
    Qv, Qt = model.predict_batch(y, ts, vo), model.predict_batch(y, ts, to)
    Yv, Yt = actuals(y, vo, H), actuals(y, to, H)
    rows = []
    if "raw" in calib:
        rows.append({"model": label, "trace": name, "calib": "raw", **scores(Yt, Qt)})
    if "split" in calib:
        rows.append({"model": label, "trace": name, "calib": "split", **scores(Yt, OneSidedConformal().fit(Qv, Yv).apply(Qt))})
    if "aci" in calib:
        Qa = aci_stream(y, to, Qt, gamma=0.005, window=1440, init_scores=Yv[..., None] - Qv)
        rows.append({"model": label, "trace": name, "calib": "aci", **scores(Yt, Qa)})
    return rows, (Qv, Qt, Yv, Yt)


def save(df, name):
    df.to_csv(OUT / name, index=False)
    print(f"saved {name}")
