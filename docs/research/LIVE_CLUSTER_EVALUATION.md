# Live validation status

Kind v0.27.0 rejected local cluster creation because the rootless Docker provider requires systemd Delegate=yes. Docker reported no cgroup driver. No cluster deployment, pod startup distributions, applied scaling actions, measured HPA comparison or simulation-to-cluster agreement was obtained.

On a suitable local machine run the dedicated kind demo script in dry run, confirm the kind-kubecast context and collect lifecycle observations with python scripts/measure_cluster.py followed by a fresh CSV filename. The script samples current conditions for two minutes. The operator checks for a conflicting HPA before any write and fails closed on API errors. This check cannot eliminate a race with concurrent deployment changes. Isolate comparison runs and keep writes disabled until explicitly authorized.

The current live service uses the recent-peak fallback. The combined research policy is evaluated offline only. Deployment of that policy, multiple service manifests, raw offered/received traffic and latency export, readiness fitting and matched cluster validation remain required.
