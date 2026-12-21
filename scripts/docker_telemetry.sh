#!/usr/bin/env bash
# Single fixed worker. No Kubernetes API, credentials or external port bindings.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-results/runs/docker-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p results/runs
mkdir "$out"
net="kc-check-$$"
docker network create "$net" >/dev/null
ids=()
cleanup() {
    for id in "${ids[@]}"; do docker rm -f "$id" >/dev/null || true; done
    docker network rm "$net" >/dev/null || true
}
trap cleanup EXIT
create() {
    id=$(docker create -e NO_PROXY=app,brain,prom,generator,localhost,127.0.0.1 -e no_proxy=app,brain,prom,generator,localhost,127.0.0.1 --network "$net" --network-alias "$1" "${@:2}")
    ids+=("$id")
}
cat > "$out/prometheus.yml" <<'YAML'
global:
  scrape_interval: 1s
  scrape_timeout: 900ms
scrape_configs:
  - job_name: app
    metrics_path: /metrics/
    static_configs:
      - targets: ['app:8080']
        labels: {namespace: kubecast-demo, app: kubecast-app}
  - job_name: generator
    static_configs:
      - targets: ['generator:9100']
        labels: {namespace: kubecast-demo, app: loadgen}
YAML
chmod 644 "$out/prometheus.yml"
create app -e STARTUP_DELAY=0 -e WORK_MS=8 kubecast-demo-app:dev
docker start "$id"
create brain -e MODE=live kubecast-brain:dev
docker start "$id"
create prom prom/prometheus:v2.55.1
docker cp "$out/prometheus.yml" "$id:/etc/prometheus/prometheus.yml"
docker start "$id"
create generator kubecast-loadgen:dev --trace=/tmp/input.csv --url=http://app:8080 --steps=18 --step-seconds=5 --scale=.005 --out=/tmp/replay --hold
gen=$id
docker cp data/processed/azure_app1.csv "$gen:/tmp/input.csv"
create collector -i -e STEP_SECONDS=5 -e PROMETHEUS_URL=http://prom:9090 kubecast-operator:dev python -u -
docker start "$gen"
docker start -ai "$id" > "$out/observations.jsonl" <<'PY'
import controller as c
import requests, time, json
start=time.monotonic()
for i in range(17):
    time.sleep(max(0,start+7+5*i-time.monotonic()))
    d=c.telemetry()
    stamp=c.prom_scalar('min(timestamp(app_requests_total{app="kubecast-app"}))')
    completed=c.prom_scalar('sum(increase(app_requests_total{app="kubecast-app"}[5s]))')
    if stamp is None or completed is None: continue
    r=requests.post("http://brain:8000/api/v1/observe",json=dict(d,completed=completed,timestamp=stamp,
        ready=1,current=1,dry_run=True,seconds=5),timeout=3)
    r.raise_for_status()
    print(json.dumps(r.json()))
history=requests.get("http://brain:8000/api/v1/cluster",timeout=3).json()
assert any(row["shadow_desired"] is not None and row["p95_ms"] is not None for row in history)
PY
sleep 6
docker cp "$gen:/tmp/replay/requests.csv" "$out/requests.csv"
python - "$out" <<'PY'
import pandas as pd,sys
from pathlib import Path
out=Path(sys.argv[1])
requests=pd.read_csv(out/'requests.csv')
expected=(pd.read_csv('data/processed/azure_app1.csv').y[:18]*.005).round().sum()
assert len(requests)==expected and requests.status.eq(200).all()
print(len(requests),requests.latency_ms.quantile(.95))
PY
