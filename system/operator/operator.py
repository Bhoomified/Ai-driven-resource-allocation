"""KubeCast operator: the loop that connects the cluster to the brain.

Every STEP_SECONDS (one "trace minute" in the demo, one real minute in production):
  1. read how many requests the target served in the last step (Prometheus)
  2. read the deployment spec and ready replica count
  3. POST the observation to the brain, get back the desired replica count
  4. patch the Deployment's scale subresource (unless DRY_RUN=1)

It is a plain loop on purpose: easy to read, easy to debug, no framework needed.
"""

import logging
import math
import os
import time


import requests
from kubernetes import client, config

NS = os.getenv("TARGET_NAMESPACE", "kubecast-demo")
TARGET = os.getenv("TARGET_DEPLOYMENT", "kubecast-app")
PROM = os.getenv("PROMETHEUS_URL", "http://prometheus.monitoring.svc:9090").rstrip("/")
BRAIN = os.getenv("BRAIN_URL", "http://kubecast-brain.kubecast-system.svc:8000").rstrip(
    "/"
)
STEP = int(os.getenv("STEP_SECONDS", "15"))
DRY = os.getenv("DRY_RUN", "1") == "1"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("kubecast-operator")


def prom_scalar(q, default=None):
    r = requests.get(f"{PROM}/api/v1/query", params={"query": q}, timeout=3)
    r.raise_for_status()
    res = r.json()["data"]["result"]
    return float(res[0]["value"][1]) if res else default


def telemetry():
    labels = f'namespace="{NS}",app="{TARGET}"'

    def scalar(q):
        value = prom_scalar(q)
        return (
            value if value is not None and math.isfinite(value) and value >= 0 else None
        )

    def counter(name, selector):
        return scalar(f"sum(increase({name}{{{selector}}}[{STEP}s]))")

    result = dict(
        offered=counter(
            "loadgen_requests_sent_total", f'namespace="{NS}",app="loadgen"'
        ),
        received=counter("app_received_total", labels),
        successful=counter("app_requests_total", labels + ',status=~"2.."'),
        failed=counter("app_requests_total", labels + ',status!~"2.."'),
    )
    for p in [50, 95, 99]:
        result[f"p{p}_ms"] = scalar(
            f"1000*histogram_quantile({p / 100},sum by(le)(rate(app_request_duration_seconds_bucket{{{labels}}}[{STEP}s])))"
        )
    return result


def main():
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    apps = client.AppsV1Api()
    autoscaling = client.AutoscalingV2Api()
    nxt = time.monotonic()
    log.info(f"scaling {NS}/{TARGET} every {STEP}s via {BRAIN} (dry run: {DRY})")
    while True:
        try:
            selector = f'app_requests_total{{namespace="{NS}",app="{TARGET}"}}'
            stamp = prom_scalar(f"min(timestamp({selector}))")
            if stamp is None or time.time() - stamp > STEP:
                raise RuntimeError("Missing or stale counters")
            reqs = prom_scalar(f"sum(increase({selector}[{STEP}s]))")
            if reqs is None:
                raise RuntimeError("No completed request estimate")
            dep = apps.read_namespaced_deployment(TARGET, NS)
            cur = dep.spec.replicas
            response = requests.post(
                f"{BRAIN}/api/v1/observe",
                json=dict(
                    **telemetry(),
                    timestamp=stamp,
                    completed=reqs,
                    seconds=STEP,
                    current=cur,
                    ready=dep.status.ready_replicas or 0,
                    dry_run=DRY,
                ),
                timeout=5,
            )
            response.raise_for_status()
            want = int(response.json()["desired"])
            if not 1 <= want <= 10:
                raise ValueError("Unsafe target")
            if want != cur and not DRY:
                targets = autoscaling.list_namespaced_horizontal_pod_autoscaler(
                    NS
                ).items
                if any(
                    h.spec.scale_target_ref.name == TARGET
                    and h.spec.scale_target_ref.kind == "Deployment"
                    for h in targets
                ):
                    raise RuntimeError(
                        "Refusing scale while HPA targets the same Deployment"
                    )
                apps.patch_namespaced_deployment_scale(
                    TARGET,
                    NS,
                    {
                        "metadata": {"resourceVersion": dep.metadata.resource_version},
                        "spec": {"replicas": want},
                    },
                )
            log.info("completed estimate %.1f pods %s -> %s", reqs, cur, want)
        except Exception as exc:  # keep looping whatever happens
            log.error(f"tick failed: {exc}")
        nxt += STEP
        time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    main()
