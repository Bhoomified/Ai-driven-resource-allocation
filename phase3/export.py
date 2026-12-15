"""Build a portable, self-contained replay from measured benchmark outputs."""

import json
import pandas as pd
from .study import OUT, ROOT

data = {
    k: json.loads(pd.read_csv(OUT / f"{k}.csv").round(5).to_json(orient="records"))
    for k in ("forecast", "summary", "effects", "sequence")
}
data["traces"] = {}
for path in sorted(OUT.glob("azure_app*/replay.csv")):
    df = pd.read_csv(path).drop(columns=["actual"])
    data["traces"][path.parent.name] = json.loads(
        df.round(2).to_json(orient="split", index=False)
    )
assert len(data["traces"]) == 5
template = (ROOT / "phase3/index.html").read_text()
(OUT / "dashboard.html").write_text(
    template.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
)
