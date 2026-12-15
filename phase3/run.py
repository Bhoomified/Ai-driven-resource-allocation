"""Each execution gets a fresh directory. Keep incomplete outputs for diagnosis."""

import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import distributions

root = Path(__file__).resolve().parents[1]
folder = (
    root / "results/runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
)
folder.mkdir(parents=True)
print(folder, flush=True)
meta = dict(
    commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip(),
    modified=subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
    hardware=platform.uname().machine,
    python=platform.python_version(),
    packages={d.name: d.version for d in distributions()},
    seed=42,
    delay_seeds=list(range(5)),
    status="incomplete",
    timings={},
)
start = time.monotonic()
try:
    for stage in ["study", "sequence", "benchmark", "figures", "export"]:
        tick = time.monotonic()
        with (folder / f"{stage}.log").open("x") as log:
            subprocess.run(
                [sys.executable, "-m", f"phase3.{stage}"],
                check=True,
                cwd=root,
                env=dict(os.environ, KC_RUN=str(folder), OMP_NUM_THREADS="2"),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        meta["timings"][stage] = time.monotonic() - tick
    meta["status"] = "complete"
finally:
    meta["seconds"] = time.monotonic() - start
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
