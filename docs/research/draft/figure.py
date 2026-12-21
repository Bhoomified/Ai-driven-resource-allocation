"""Regenerate the AWS coverage and width panel from the measured run."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
frame = pd.read_csv(here.parents[2] / "results/followup/elb.csv")
a = frame.query("horizon_minutes == 10 and model == 'MLP'").set_index("protocol").loc[["zero-shot","few-shot","local"]]
fig, axes = plt.subplots(1, 2, figsize=(8, 1.65), layout="constrained")
for ax, values, title, bound in zip(axes,[100*a.coverage80,a.width80],["Coverage (%)","Width (requests per bin)"],[106,180]):
    bars=ax.barh(["Source","One day","Local"],values,color=["#994121","#006b76","#334f72"],height=.55)
    ax.invert_yaxis()
    ax.set_xlim(0,bound)
    ax.set_title(title,fontsize=11)
    ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
axes[0].axvline(80,color="#222",ls="--",lw=1)
fig.savefig(here/"aws.png",dpi=190)
