"""Produce a portable snapshot of historical extension measurements."""

from importlib.metadata import version
import json
import platform
import matplotlib.pyplot as plt
import pandas as pd
from phase3.datasets import OUT, digest
from phase3.storage import metadata
from phase3.forecasting import PROFILE


def run():
    models = pd.read_csv(OUT / "models.csv")
    transfer = models.groupby(
        ["setting", "source", "model", "horizon"], as_index=False
    )[
        [
            "mae",
            "wape",
            "relative_mae",
            "mase",
            "coverage80",
            "inference_us",
            "train_s",
            "model_bytes",
        ]
    ].mean()
    transfer.to_csv(OUT / "transfer.csv", index=False)
    policies = pd.read_csv(OUT / "policies.csv")
    policies.groupby(["policy", "service"], as_index=False)[
        ["shortage_rate", "pod_minutes", "moves"]
    ].mean().to_csv(OUT / "scaling.csv", index=False)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.7), layout="constrained")
    for ax, setting in zip(axes, ["held-out", "zero-shot"]):
        group = transfer.query("setting==@setting and horizon==10").sort_values("wape")
        ax.barh(group.model, 100 * group.wape, color="#23638a")
        ax.set(title=setting, xlabel="10-minute mean WAPE (%)")
        ax.invert_yaxis()
    fig.savefig(OUT / "transfer.pdf")
    fig.savefig(OUT / "transfer.png", dpi=300)
    fig, ax = plt.subplots(figsize=(3.5, 3.7), layout="constrained")
    means = policies.groupby("policy").shortage_rate.mean().sort_values()
    ax.barh(means.index, 100 * means, color="#027b73")
    ax.set_xlabel("Simulated shortage minutes (%)")
    fig.savefig(OUT / "policies.pdf")
    fig.savefig(OUT / "policies.png", dpi=300)
    manifest = dict(
        profile=PROFILE,
        seed=42,
        python=platform.python_version(),
        machine=platform.machine(),
        versions={
            k: version(k)
            for k in [
                "pandas",
                "torch",
                "optuna",
                "catboost",
                "xgboost-cpu" if platform.system() == "Linux" else "xgboost",
                "lightgbm",
                "duckdb",
                "numpy",
            ]
        },
        files={p.name: digest(p) for p in sorted(OUT.glob("*.csv"))},
    )
    (OUT / "extension.json").write_text(json.dumps(manifest, indent=2))
    metadata(OUT)


if __name__ == "__main__":
    run()
