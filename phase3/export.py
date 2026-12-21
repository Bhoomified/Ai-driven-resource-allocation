"""Build a portable, self-contained replay from measured benchmark outputs."""

import json
import pandas as pd
from .console import render
from .study import OUT, ROOT

data = {
    k: json.loads(pd.read_csv(OUT / f"{k}.csv").round(5).to_json(orient="records"))
    for k in ("forecast", "summary", "effects", "sequence")
}
for name in (
    "transfer",
    "scaling",
    "datasets",
    "trials",
    "curves",
    "database_benchmarks",
    "paired",
    "profiles",
):
    df = pd.read_csv(ROOT / "results/extension" / f"{name}.csv")
    data[name] = json.loads(df.round(6).to_json(orient="records"))
for name, file in (("elb", "elb"), ("blocks", "blocks"), ("sweep", "profiles")):
    frame = pd.read_csv(ROOT / "results/followup" / f"{file}.csv")
    data[name] = json.loads(frame.round(6).to_json(orient="records"))
data["traces"] = {}
for path in sorted(OUT.glob("azure_app*/replay.csv")):
    df = pd.read_csv(path).drop(columns=["actual"])
    data["traces"][path.parent.name] = json.loads(
        df.round(2).to_json(orient="split", index=False)
    )
assert len(data["traces"]) == 5
template = (ROOT / "phase3/index.html").read_text()
research = template.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
dashboard = render(research)
for output in (OUT / "dashboard.html", ROOT / "KubeCast_Dashboard.html"):
    output.write_text(dashboard, encoding="utf-8")
