"""E1-E4: LightGBM ablations on real Azure data.
E1 feature sets (per-app), E2 target transform, E3 per-app vs global (5 apps) vs global-25, then
feature importance. Writes results/phase2/lgbm_ablation.csv
"""
from common import *
from lgbm_v2 import LGBMQuantileV2
from kubecast.baselines_fc import NaiveQuantile, SeasonalNaiveQuantile

rows = []
data = {n: get(n) for n in APPS}

# baselines
for n, (y, ts, sp) in data.items():
    r, _ = evaluate(NaiveQuantile(), n, y, ts, sp, "naive"); rows += r
    r, _ = evaluate(SeasonalNaiveQuantile().fit(y, sp["train"]), n, y, ts, sp, "seasonal_naive"); rows += r
print("baselines done", flush=True)

# E1: feature sets, per-app, ratio target (Phase 1 style)
for fs in ["lags", "roll", "cal", "yday", "v2"]:
    for n, (y, ts, sp) in data.items():
        m = LGBMQuantileV2(fset=fs, target="ratio").fit(y, ts, sp["train"], sp["val"])
        r, _ = evaluate(m, n, y, ts, sp, f"E1_fset={fs}")
        for x in r: x["train_s"] = m.train_seconds
        rows += r
    print("E1", fs, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "lgbm_ablation.csv", index=False)

# E2: target transform with the v2 features
for tg in ["log", "raw"]:
    for n, (y, ts, sp) in data.items():
        m = LGBMQuantileV2(fset="v2", target=tg).fit(y, ts, sp["train"], sp["val"])
        r, _ = evaluate(m, n, y, ts, sp, f"E2_target={tg}"); rows += r
    print("E2", tg, flush=True)

# E3: global models (one model for all apps)
for label, pool in [("E3_global5", APPS), ("E3_global25", APPS + EXTRA)]:
    series = []
    for n in pool:
        y, ts, sp = data[n] if n in data else get(n)
        series.append((y, ts, sp["train"], sp["val"]))
    m = LGBMQuantileV2(fset="v2", target="log").fit_many(series)
    for n, (y, ts, sp) in data.items():
        r, _ = evaluate(m, n, y, ts, sp, label)
        for x in r: x["train_s"] = m.train_seconds
        rows += r
    if label == "E3_global25":
        m.importance(0.5).to_csv(OUT / "lgbm_importance_q50.csv")
        m.importance(0.9).to_csv(OUT / "lgbm_importance_q90.csv")
    print(label, round(m.train_seconds), "s", flush=True)

df = pd.DataFrame(rows); save(df, "lgbm_ablation.csv")
print(df.groupby(["model", "calib"])[["wql", "wape", "coverage80", "width80_rel", "under_p90"]].mean().round(4).to_string())
