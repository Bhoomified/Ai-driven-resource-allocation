"""Package the control room with the research console for offline and ASGI use."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(research):
    template = (ROOT / "system/dashboard/index.html").read_text()
    data = json.loads((ROOT / "results/phase2/dashboard_embed.json").read_text())
    data["leaderboard"] = json.loads((ROOT / "results/phase2/leaderboard.json").read_text())
    for trace in data["traces"].values():
        archive = trace["policies"]
        trace["policies"] = {q: archive[key] for q, key in zip(("75", "90", "95"), ("3", "9", "19"))}
    data["comparison"] = json.loads((ROOT / "docs/evidence/mac-comparison.json").read_text())
    font = next(line for line in template.splitlines() if line.startswith("@font-face"))
    data["research"] = research.replace("<style>", "<style>" + font, 1)
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("<!--EMBED-->", f"<script>window.KUBECAST_EMBED={payload};</script>")
