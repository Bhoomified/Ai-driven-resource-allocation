# Kubernetes evidence

The [Mac experiment](../../MAC_VALIDATION.md#completed-mac-comparison-on-20-december-2026) compared CPU HPA and Ridge in separate sessions. The [window summaries](../evidence/mac-comparison.json) show that successful p95 differed before scale-out. This limits attribution. The combined simulation controller remains untested on Kubernetes.

## Earlier cloud attempt

Kind v0.27.0 rejected local cluster creation because the rootless Docker provider requires systemd Delegate=yes. Docker reported no cgroup driver. No cluster deployment, pod startup distributions, applied scaling actions, measured HPA comparison or simulation-to-cluster agreement was obtained.

On a suitable local machine run the dedicated kind demo script in dry run, confirm the kind-kubecast context and collect lifecycle observations with python scripts/measure_cluster.py followed by a fresh CSV filename. The script samples current conditions for two minutes. The operator checks for a conflicting HPA before any write and fails closed on API errors. This check cannot eliminate a race with concurrent deployment changes. Isolate comparison runs and keep writes disabled until explicitly authorized.

The current live service uses the recent-peak fallback. The combined research policy is evaluated offline only. Deployment of that policy, multiple service manifests, raw offered/received traffic and latency export, readiness fitting and matched cluster validation remain required.
