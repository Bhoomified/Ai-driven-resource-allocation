"""Copy the self-contained Phase 3 console to a portable file."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "KubeCast_Dashboard.html"
shutil.copyfile(ROOT / "results/phase3/dashboard.html", out)
print("wrote", out, out.stat().st_size // 1024, "KB")
