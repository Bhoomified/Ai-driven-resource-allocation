# Extension reproduction

Use the feature checkout root, Python 3.11 and an isolated environment. Install the CPU torch wheel first on Linux, then run the following commands.

```sh
python -m pip install -r requirements-extension.txt
KC_PROFILE=smoke bash experiments/phase3/extension.sh
```

The standard setting uses four trials, up to twenty neural epochs and training stride six. Smoke uses one trial, three epochs and stride thirty. Research uses twenty trials, sixty epochs and stride one. The first run downloads the checksum-pinned Azure 2021 archive to data/raw and needs a C++ toolchain for unrar-cffi. Use libomp for LightGBM on macOS. GPU execution is optional. A separate notebook exercises resumable GRU training.

By default the script starts only the compute workload and uses embedded storage. It creates a new directory in results/runs. Inspect status.txt, stage logs, extension.json, checkpoints and metadata.sqlite. Local pickle checkpoints are trusted artifacts. Never load an untrusted pickle. Use scripts/check_dashboard.py with the service running on port 8010 to test the archived export.

For the full experiment only, on an isolated local machine with Docker and unused loopback ports, run the following commands. Start just the required subset if resources are limited. Wait for PostgreSQL, TimescaleDB, MongoDB, Redis and InfluxDB to accept connections. The reference run used individual containers with the same ports. The Compose file was syntax-checked.

```sh
docker compose -f compose.research.yml --profile '*' up -d
KC_ENGINES='sqlite duckdb postgres timescale influx' KC_SERVICES='compute postgres redis mongo timescale' KC_PROFILE=standard bash experiments/phase3/extension.sh
docker compose -f compose.research.yml --profile '*' down
```

Do not run this trust-based local database configuration on a shared host. The HTTP profiler uses ports 18701 and 18702. Runtimes, load and hardware can affect latency and derived capacity. Reproduce the archived policy comparison with archived profiles if isolating variation in the forecast pipeline. The reference run was assembled in stages, with training from eed50f1 and final policy logic in f627d4a. The smoke run exercised the full wrapper separately. Keep archived evidence unchanged. The offline dashboard embeds the checked-in results/extension tables and earlier Phase 3 replay. New runs stay separate.

The main table and figure export is python -m phase3.benchmarks.report with KC_EXT pointing to a completed run. The dashboard rebuild also needs the earlier per-application replay files from phase3.run. Verify the archived checksums with colab/phase3/10_Transfer.ipynb.
