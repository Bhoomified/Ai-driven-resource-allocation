"""E11 (RQ2 on CPU): cold start. Each test app is treated as a brand-new service from the first minute
of its test days. Forecasters never saw that app: naive, LightGBM v2 and GRU v2 trained on the 20 extra apps.
(Chronos-Bolt zero-shot / fine-tuned is run in Sneha's Colab notebook - Hugging Face is needed.)"""
from common import *
import torch
from lgbm_v2 import LGBMQuantileV2
from gru_v2 import SeqForecasterV2
from coldstart import coldstart_eval
from kubecast.baselines_fc import NaiveQuantile
torch.set_num_threads(2)
pool = [get(n) for n in EXTRA]
lg = LGBMQuantileV2({"n_estimators": 400}, fset="v2", target="log").fit_many([(y, ts, sp["train"], sp["val"]) for y, ts, sp in pool])
gr = SeqForecasterV2("gru", window=120, epochs=5).fit([(y, ts, sp["train"]) for y, ts, sp in pool[:10]],
                                                       [(y, ts, sp["val"]) for y, ts, sp in pool[:10]], verbose=True)
out = []
for n in APPS:
    y, ts, sp = get(n)
    df = coldstart_eval(y, ts, sp["test"][0], {"naive": NaiveQuantile(), "lightgbm_other_apps": lg, "gru_other_apps": gr}, hours=6)
    df["trace"] = n; out.append(df); print(n, flush=True)
df = pd.concat(out); save(df, "coldstart_cpu.csv")
print(df.groupby(["forecaster", "variant"])[["coverage80", "under_p90", "pinball_avg"]].mean().round(3).to_string())
print(df[df.hour.isin([1, 6])].groupby(["forecaster", "variant", "hour"])["coverage80"].mean().unstack().round(3).to_string())
