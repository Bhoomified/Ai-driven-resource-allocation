# Quick start

Open results/phase3/dashboard.html directly for a local demonstration. For an API on macOS with Python 3.11 installed, run from the checkout root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r phase3/requirements.txt
python -m uvicorn phase3.api:app --port 8010
```

On the prepared cloud machine use `source /workspace/kube-env/bin/activate` instead of creating a new environment. Check /healthz for replay and open the root route on the selected port. Docker Compose uses port 8000 via `docker compose up --build`. If a managed proxy uses a private trust chain, the Dockerfile accepts a BuildKit secret named ca containing the approved CA bundle. Keep TLS verification enabled.
