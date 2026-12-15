#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export KC_EXT="${KC_EXT:-results/runs/ext-$(date -u +%Y%m%dT%H%M%SZ)}"
export KC_PROFILE="${KC_PROFILE:-standard}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p results/runs
mkdir "$KC_EXT"
echo "$KC_EXT"
git rev-parse HEAD > "$KC_EXT/revision.txt"
date -u > "$KC_EXT/start.txt"
echo running > "$KC_EXT/status.txt"
trap 'echo failed > "$KC_EXT/status.txt"' ERR
python -c 'from phase3.datasets import prepare;prepare()' > "$KC_EXT/inputs.log" 2>&1
python -c 'from phase3.forecasting import execute;execute()' > "$KC_EXT/fit.log" 2>&1
python -m phase3.benchmarks.storage > "$KC_EXT/db.log" 2>&1
python -c 'from phase3.capacity import asyncio,run;asyncio.run(run())' > "$KC_EXT/services.log" 2>&1
python -m phase3.benchmarks.policies > "$KC_EXT/policies.log" 2>&1
python -m phase3.benchmarks.report > "$KC_EXT/report.log" 2>&1
date -u > "$KC_EXT/end.txt"
echo complete > "$KC_EXT/status.txt"
