# KubeCast on Apple Silicon

Use Terminal in a clean checkout. Close unrelated heavy apps on a memory-constrained Mac. No GPU or local ML environment is needed to collect a real Kubernetes dry run.

## Get the branch

If the project is already on your Mac, open Terminal in the repository folder. Run `git status --short` first. If it lists work, keep that directory untouched and use a fresh copy below. Otherwise run:

```bash
git fetch origin
git switch phase3-research-upgrade
git pull --ff-only origin phase3-research-upgrade
```

For a fresh copy in a new folder use:

```bash
cd "$HOME"
git clone --single-branch --branch phase3-research-upgrade https://github.com/Bhoomified/Ai-driven-resource-allocation.git KubeCast-lab
cd KubeCast-lab
```

## Prepare your Mac

Install [Homebrew](https://brew.sh) first if absent. Install [Docker Desktop for Apple Silicon](https://docs.docker.com/desktop/setup/install/mac-install/) if absent. Docker Desktop's built-in Kubernetes is unnecessary. The script uses kind. Open Docker Desktop and wait until its engine is running.

```bash
brew install kind kubectl python@3.11
open -a Docker
docker info --format '{{.ServerVersion}}'
python3.11 scripts/mac_validation.py --check
```

Expect 2,948 planned requests and four tool paths. If Docker is using a remote context, switch to the local Docker Desktop engine first. If builds target the wrong architecture, check that DOCKER_DEFAULT_PLATFORM has not been forced to linux/amd64.

## Collect a short run

```bash
python3.11 scripts/mac_validation.py
open results/runs
```

The script builds the four images, creates a fresh single-node kind cluster called kubecast-lab with a temporary kubeconfig, waits for the deployments and plays 20 trace minutes at 15 seconds each. The initial image downloads take extra time. Recommendations stay in dry run. The script refuses to reuse an existing cluster. A zero exit requires the expected number of request records, at least one success, a predictive recommendation and dry-run observations. Inspect success counts and p95 in summary.json. This checks instrumentation. It does not measure automatic scaling benefits against HPA.

The ZIP contains request records, operator log, API frames, workload slice, latest pod conditions and a summary. Review logs before sharing. No kubeconfig is included. On failure preserve the terminal error and partial results. A missing ZIP means validation did not finish.

## Inspect while the cluster exists

In a separate terminal use a temporary config so you do not alter another cluster. Leave port-forward running while viewing the dashboard.

```bash
export KUBECONFIG="$(mktemp)"
kind get kubeconfig --name kubecast-lab > "$KUBECONFIG"
kubectl config current-context
kubectl --context kind-kubecast-lab get pods -A
kubectl --context kind-kubecast-lab -n kubecast-system logs deployment/kubecast-operator --tail=30
kubectl --context kind-kubecast-lab -n kubecast-system port-forward service/kubecast-brain 8010:8000
```

Open http://127.0.0.1:8010 and choose Live Kubernetes Cluster. Historical replay panels remain offline. Stop port-forward with Control-C. Close the separate terminal. After saving the ZIP, remove only the disposable cluster you created:

```bash
kind delete cluster --name kubecast-lab
```

## Optional traces

Run separately from the project root. Each command uses curl, checks gzip integrity and documented fields, and stores a source fingerprint and observed intervals in a new results/runs folder. Raw files stay under ignored data/raw. NASA outputs request counts and errors. Alibaba processes the first hour of the first Node archive, with CPU and memory kept separate. The script downloads the entire first shard before sampling. Compressed limits are 2 GiB for Alibaba and 256 MiB for NASA. If curl reports error 63, check free space with `df -h .` before increasing the limit with `--max-mib 4096`. Review publisher terms before use. No full Alibaba download is needed.

```bash
python3.11 scripts/optional_traces.py nasa
python3.11 scripts/optional_traces.py alibaba
```

If a source fails, retain the exact error. Do not disable TLS verification. These commands prepare data only.

## Colab

Use separate runtimes. Open [04 Chronos zero-shot](https://colab.research.google.com/github/Bhoomified/Ai-driven-resource-allocation/blob/phase3-research-upgrade/colab/phase3/04_Chronos_zero_shot.ipynb), select a free GPU if available, then run all. This downloads pretrained weights for inference. A CPU can also run it. After the export cell run:

```python
from google.colab import files
files.download(str(work / "analysis.csv"))
```

For training open [11 Resume GRU](https://colab.research.google.com/github/Bhoomified/Ai-driven-resource-allocation/blob/phase3-research-upgrade/colab/phase3/11_Resume_GRU.ipynb). Choose Runtime → Change runtime type → T4 GPU if available. To retain checkpoints add this cell at the top before running all:

```python
from google.colab import drive
import os, torch
drive.mount("/content/drive")
os.environ["KC_CHECKPOINT"] = "/content/drive/MyDrive/KubeCast/phase3-gru.pt"
os.environ["KC_EPOCHS"] = "20"
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

Only resume a checkpoint you created yourself. The notebook resumes from the next epoch. KC_EPOCHS is the total target. Save a copy of the notebook with its printed validation losses. This notebook does not evaluate the test set. The earlier CPU experiments need no rerun. If the repository requires authentication, use Colab's GitHub picker with access to the repository and make sure the checkout itself is accessible to the runtime. Never put tokens in notebook code.

## Incomplete replay with no shadow recommendations

The first 2,948-attempt Mac run recorded 1,467 HTTP 200 responses, 1,179 timeouts and 302 client errors. Successful request p95 was 5,372.1 ms. All 14 observations were dry runs. Gaps prevented a continuous 12-sample forecast window. This run cannot establish predictive scaling performance.

After the original replay finishes, run `caffeinate -i python3.11 scripts/mac_validation.py --resume --light` once. This keeps the original pod and trace, creates loadgen-light and sends 590 requests over five minutes. Treat it as a separate diagnostic. The script filters observations by the new pod start time. Both pods share the loadgen metrics label, so the original must be idle. A ZIP ending in -incomplete records a failed validation.

## Light replay result

[Reconstructed summary](docs/evidence/mac-light-summary.json) from the Mac replay on 18 December 2026. All 590 requests returned HTTP 200. Counts matched the scaled trace at every step. The 95th percentile was 282.3 ms.

The observation export contained 65 frames including earlier activity. The load generator start timestamp was unavailable, so this reconstruction uses the final 20 consecutive positive offered counts following a zero count (01:22:26 through 01:27:11 UTC). All 20 frames showed one ready replica and dry-run mode. The shadow policy recommended one replica 17 times and two replicas three times. The predictor could use earlier idle history. No scaling was applied. The lower traffic and changed cluster conditions prevent attributing latency or success differences to the policy.

## Native CPU HPA versus live ridge scaling

With the previous replays idle, run `caffeinate -i python3.11 scripts/mac_compare.py --install-metrics` from the Phase 3 checkout. Allow roughly 16 minutes plus image pulls. Keep Docker running. Use only the local single-node kubecast-lab with the demo and loadgen images already loaded. The optional flag installs checksum-pinned Metrics Server v0.8.0 if the metrics API is missing. It disables kubelet certificate verification for that lab component only and leaves it installed. Never use this configuration in production.

Each arm creates and removes its own temporary namespace. The existing dry-run operator remains unchanged. Native autoscaling/v2 targets 70% CPU. A host process runs phase3.shadow.recommend with 4 requests/s per replica using measured loadgen sent counts at 15-second intervals, holding one replica during warm-up. Both arms allow 1–3 replicas. Each replays 24 Azure-derived intervals with a synthetic burst (steps 13–20), seed 7 and 1,113 requests. The same schedule is used for both arms. CPU and offered traffic are different signals. This compares whole policies and does not isolate forecasting effects.

Save the compare-*.zip under results/runs. Inspect frames.json for observed changes in requested and ready replicas. A completed replay alone does not establish scale-out. Ready replica-seconds are sampled estimates. Repeat with --ridge-first to check order effects before drawing conclusions. A forced process exit may leave a temporary namespace behind.

### Kubelet scrape timeouts

For an installed Metrics Server reporting repeated kubelet timeouts on kubecast-lab, run `caffeinate -i python3.11 scripts/mac_compare.py --repair-metrics`. If node metrics already work, the script skips the patch. Otherwise it compares the Docker and node addresses and checks the kubelet resource endpoint via the API server. If those checks pass, it moves the pinned Metrics Server deployment to the kind node network on port 10443 and allows five seconds for probes. This lab-only change persists. To undo it immediately after this patch if needed, use `kubectl --kubeconfig /tmp/kubecast-lab-config --context kind-kubecast-lab -n kube-system rollout undo deployment/metrics-server`. A healthy metrics API allows the paired trial to start automatically.

### Resume after an interrupted Ridge trial

The 20261220-221154 run recorded 1,112 HTTP successes in 1,113 attempts, 795.7 ms successful p95 and one peak ready replica for HPA. Ridge lost API connectivity after six frames, before forecasting. Keep the original archive. Run `caffeinate -i python3.11 scripts/mac_compare.py --resume-hpa results/runs/compare-20261220-221154-incomplete.zip` after the previous temporary namespace has been removed. This validates the trace, request counts, HPA observations and summary, skips Metrics Server setup, and starts a fresh Ridge trial. The combined archive records separate runs in baseline.json. Conditions may differ between sessions, so use this as a preliminary comparison.

## Completed Mac comparison on 20 December 2026

The [verified aggregates](docs/evidence/mac-comparison.json) cover two separate sessions on the same 24-step workload. Each controller recorded 1,113 requests and 25 replica samples. The initial Ridge metrics connection refusal recovered before sampling.

| Controller | HTTP 200 | Successful p95 | Peak ready | Sampled ready replica-seconds |
|---|---:|---:|---:|---:|
| CPU HPA | 1,112 | 795.7 ms | 1 | 360.2 |
| Ridge | 1,113 | 600.5 ms | 2 | 465.4 |

![Successful request latency and replica readiness](docs/evidence/mac-comparison.png)

Ridge recorded 24.5% lower successful p95 and 29.2% more sampled ready replica-seconds. The latency series shows per-step percentiles at nominal step ends. The replica series uses observed sample times. At 210.36 seconds, after the burst began, the observed rate of 5.53 requests/s already exceeded the policy capacity of 4. Both forecasts also exceeded capacity. The observed rate alone justified scale-out. This demonstrates applied scaling and subsequent scale-in. Repeated order-balanced runs and a rate-only control would be needed to isolate forecasting benefits.
