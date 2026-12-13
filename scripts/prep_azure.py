import sys, tarfile, numpy as np, pandas as pd
from pathlib import Path
arc, raw, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc) as tar:
    for m in tar.getmembers():
        if "invocations_per_function" in m.name and m.isfile():
            m.name = Path(m.name).name; tar.extract(m, raw, filter="data")
cols = [str(i) for i in range(1, 1441)]; per_day = []; per_day_all = []
for d in range(1, 15):
    df = pd.read_csv(raw / f"invocations_per_function_md.anon.d{d:02d}.csv")
    h = df[df["Trigger"] == "http"]
    per_day.append(h.groupby("HashApp")[cols].sum().astype("float32"))
    print("day", d, len(df), flush=True)
common = sorted(set.intersection(*[set(x.index) for x in per_day]))
full = np.concatenate([x.loc[common].to_numpy() for x in per_day], axis=1)
active, total = (full > 0).mean(1), full.sum(1)
keep = np.where(active >= 0.9)[0]; order = keep[np.argsort(-total[keep])]
print("apps with >=90% active:", len(keep))
ts = pd.date_range("2019-07-15", periods=full.shape[1], freq="min")
for k, row in enumerate(order[:5]):
    pd.DataFrame({"ts": ts, "y": full[row]}).to_csv(out / f"azure_app{k}.csv", index=False)
    print(f"azure_app{k}: mean {full[row].mean():.1f}/min max {full[row].max():.0f} active {active[row]:.1%}")
# 20 more apps (ranks 5..24) for cold-start / generalisation pool
for k, row in enumerate(order[5:25]):
    pd.DataFrame({"ts": ts, "y": full[row]}).to_csv(out / f"azure_extra{k:02d}.csv", index=False)
