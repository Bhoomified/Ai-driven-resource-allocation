"""KubeCast operator: the loop that connects the cluster to the brain.

Every STEP_SECONDS (one "trace minute" in the demo, one real minute in production):
  1. read how many requests the target served in the last step (Prometheus)
  2. read the replayed trace clock (loadgen gauge) or the wall clock
  3. POST the observation to the brain, get back the desired replica count
  4. patch the Deployment's scale subresource (unless DRY_RUN=1)

It is a plain loop on purpose: easy to read, easy to debug, no framework needed.
"""
import logging
import os
import time
from datetime import datetime, timezone

import requests
from kubernetes import client, config

NS = os.getenv("TARGET_NAMESPACE", "kubecast-demo")
TARGET = os.getenv("TARGET_DEPLOYMENT", "kubecast-app")
PROM = os.getenv("PROMETHEUS_URL", "http://prometheus.monitoring.svc:9090").rstrip("/")
BRAIN = os.getenv("BRAIN_URL", "http://kubecast-brain.kubecast-system.svc:8000").rstrip("/")
STEP = int(os.getenv("STEP_SECONDS", "15"))
DRY = os.getenv("DRY_RUN", "0") == "1"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("kubecast-operator")


def prom_scalar(q, default=0.0):
    r = requests.get(f"{PROM}/api/v1/query", params={"query": q}, timeout=3)
    r.raise_for_status()
    res = r.json()["data"]["result"]
    return float(res[0]["value"][1]) if res else default


def main():
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    apps = client.AppsV1Api()
    nxt = time.monotonic()
    log.info(f"scaling {NS}/{TARGET} every {STEP}s via {BRAIN} (dry run: {DRY})")
    while True:
        try:
            reqs = prom_scalar(f'sum(increase(app_requests_total{{namespace="{NS}"}}[{STEP}s]))')
            vt = prom_scalar("max(loadgen_virtual_time_seconds)", -1)
            ts = datetime.fromtimestamp(vt, timezone.utc) if vt > 0 else datetime.now(timezone.utc)
            cur = apps.read_namespaced_deployment_scale(TARGET, NS).spec.replicas or 0
            out = requests.post(f"{BRAIN}/api/observe", json={"ts": ts.replace(tzinfo=None).isoformat(),
                                                              "requests": reqs, "current_pods": cur}, timeout=5).json()
            want = int(out["desired"])
            if want != cur and not DRY:
                apps.patch_namespaced_deployment_scale(TARGET, NS, {"spec": {"replicas": want}})
            peak = max(out["forecast"]["q90"]) if out.get("forecast") else None
            log.info(f"t={ts:%m-%d %H:%M} load={reqs:.0f} q90peak={peak} pods {cur}->{want}")
        except Exception as exc:                      # keep looping whatever happens
            log.error(f"tick failed: {exc}")
        nxt += STEP
        time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    main()
