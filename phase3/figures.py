import matplotlib.pyplot as plt
import pandas as pd
from .study import OUT

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
base = pd.read_csv(OUT / "summary.csv").query("scenario=='base'")
fig, ax = plt.subplots(figsize=(3.5, 3.6), layout="constrained")
ax.barh(base.policy, 100 * base.shortage_rate, color="#23638a")
ax.invert_yaxis()
ax.set_xlabel("Mean minutes with insufficient capacity (%)")
fig.savefig(OUT / "shortage.pdf")
fig.savefig(OUT / "shortage.png", dpi=320)
fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
metrics = pd.read_csv(OUT / "forecast.csv")
for model, g in metrics.groupby("model"):
    ax.plot(g.groupby("horizon").wape.mean() * 100, marker="o", label=model)
ax.legend()
ax.set(xlabel="Lead time (minutes)", ylabel="Mean WAPE (%)")
fig.savefig(OUT / "accuracy.pdf")
fig.savefig(OUT / "accuracy.png", dpi=320)
