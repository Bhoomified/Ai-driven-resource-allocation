"""Builds the stand-alone dashboard (replay embedded, no backend needed): KubeCast_Dashboard.html"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
emb = json.loads((ROOT / "results/phase2/dashboard_embed.json").read_text())
lb = ROOT / "results/phase2/leaderboard.json"
if lb.exists():
    emb["leaderboard"] = json.loads(lb.read_text())
html = (ROOT / "system/dashboard/index.html").read_text()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "KubeCast_Dashboard.html"
out.write_text(html.replace("<!--EMBED-->", "<script>window.KUBECAST_EMBED=" + json.dumps(emb, separators=(",", ":")) + ";</script>"))
print("wrote", out, out.stat().st_size // 1024, "KB")
