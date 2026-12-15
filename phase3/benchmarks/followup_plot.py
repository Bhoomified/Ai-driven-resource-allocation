"""Render archived observations without running another benchmark."""

from matplotlib import pyplot as plt
import pandas as pd
from phase3.datasets import ROOT

folder = ROOT / "results/followup"
df = pd.read_csv(folder / "elb.csv").query("model=='MLP'")
profiles = pd.read_csv(folder / "profiles.csv")
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained")
for (name, g), color in zip(df.groupby("protocol"), ["#027B73", "#285894", "#b66217"]):
    axes[0].plot(
        g.horizon_minutes, g.coverage80 * 100, marker="o", color=color, label=name
    )
axes[0].axhline(80, linestyle=":", color="#676767")
axes[0].set(
    xlabel="Lead time (minutes)",
    ylabel="Coverage (%)",
    ylim=(0, 100),
    title="AWS load balancer · nominal 80%",
)
axes[0].legend(frameon=False, loc="center right")
for workers, g in profiles.groupby("workers"):
    rates = g.groupby("rps").throughput
    axes[1].plot(rates.mean(), marker="o", label=f"{workers} worker(s)")
axes[1].plot([200, 900], [200, 900], ls=":", color="#676767")
axes[1].set(
    xlabel="Scheduled requests/s",
    ylabel="Mean completed requests/s",
    title="Local services · five-second steps",
)
axes[1].legend(frameon=False)
fig.savefig(folder / "followup.pdf")
fig.savefig(folder / "followup.png", dpi=300)
