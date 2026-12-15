"""Bounded local kind demo. Only uses the Python standard library."""

import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
NAME = "kubecast-lab"
STEPS = 20
CONTEXT = "kind-" + NAME
DEMO = "kubecast-demo"
SYSTEM = "kubecast-system"


def generate(folder):
    with (ROOT / "data/processed/azure_app1.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["ts"] >= "2019-07-26 00:00"][:STEPS]
    if len(rows) != STEPS:
        raise ValueError("Trace is incomplete")
    with (folder / "trace.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ts", "y"])
        writer.writeheader()
        writer.writerows(rows)
    return sum(round(float(r["y"]) * 0.02) for r in rows)


def summarize(folder, expected):
    with (folder / "requests.csv").open() as f:
        requests = list(csv.DictReader(f))
    frames = json.loads((folder / "observations.json").read_text())
    good = sorted(float(r["latency_ms"]) for r in requests if r["status"] == "200")
    shadow = sum(r.get("shadow_desired") is not None for r in frames)
    summary = dict(
        expected=expected,
        recorded=len(requests),
        successful=len(good),
        p95_success_ms=good[math.ceil(0.95 * len(good)) - 1] if good else None,
        observations=len(frames),
        shadow_recommendations=shadow,
    )
    print(json.dumps(summary, indent=2))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    if (
        len(requests) != expected
        or not good
        or not shadow
        or not all(r["dry_run"] for r in frames)
    ):
        raise RuntimeError("Incomplete evidence. Inspect the recorded logs.")


def run(folder, config):
    os.environ["KUBECONFIG"] = str(config)
    os.environ["KIND_EXPERIMENTAL_PROVIDER"] = "docker"

    def output(*args):
        return subprocess.check_output(args, text=True)

    def cmd(*args):
        subprocess.run(args, check=True)

    def kube(*args):
        return output("kubectl", "--context", CONTEXT, *args)

    cmd("docker", "info", "--format", "Docker {{.ServerVersion}}")
    endpoint = output(
        "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
    ).strip()
    if not os.environ.get("DOCKER_HOST", endpoint).startswith("unix://"):
        raise SystemExit("Use a local Docker Desktop context.")
    if NAME in output("kind", "get", "clusters").split():
        raise SystemExit("kubecast-lab already exists. No cluster was changed.")
    if 'DRY_RUN, value: "1"' not in (ROOT / "deploy/40-operator.yaml").read_text():
        raise SystemExit("Expected dry-run operator configuration.")
    expected = generate(folder)
    cmd("bash", "scripts/build_images.sh")
    cmd(
        "kind",
        "create",
        "cluster",
        "--name",
        NAME,
        "--kubeconfig",
        str(config),
        "--wait",
        "180s",
    )
    if output("kubectl", "config", "current-context").strip() != CONTEXT:
        raise SystemExit("Unexpected context")
    for image in ("demo-app", "operator", "loadgen", "brain"):
        cmd("kind", "load", "docker-image", f"kubecast-{image}:dev", "--name", NAME)
    for manifest in (
        "00-namespaces",
        "10-prometheus",
        "20-app",
        "30-brain",
        "40-operator",
    ):
        print(kube("apply", "-f", f"deploy/{manifest}.yaml"))
    for ns, app in [
        ("monitoring", "prometheus"),
        (DEMO, "kubecast-app"),
        (SYSTEM, "kubecast-brain"),
        (SYSTEM, "kubecast-operator"),
    ]:
        print(
            kube("-n", ns, "rollout", "status", "deployment/" + app, "--timeout=240s")
        )
    kube(
        "-n",
        DEMO,
        "create",
        "configmap",
        "loadgen-trace",
        "--from-file=trace.csv=" + str(folder / "trace.csv"),
    )
    kube("-n", DEMO, "apply", "-f", "deploy/50-loadgen.yaml")
    kube("-n", DEMO, "wait", "--for=condition=Ready", "pod/loadgen", "--timeout=180s")
    print(
        "Running 20 trace minutes at 15 seconds each. Keep this terminal open.",
        flush=True,
    )
    for i in range(84):
        logs = kube("-n", DEMO, "logs", "loadgen")
        if "done, results in" in logs:
            break
        if i % 6 == 0:
            print(f"Waiting for replay, approximately {5 * i}s elapsed", flush=True)
        time.sleep(5)
    else:
        raise TimeoutError("Load generator did not finish")
    (folder / "requests.csv").write_text(
        kube("-n", DEMO, "exec", "loadgen", "--", "cat", "/results/run/requests.csv")
    )
    (folder / "operator.log").write_text(
        kube("-n", SYSTEM, "logs", "deployment/kubecast-operator")
    )
    pods = json.loads(
        kube("-n", DEMO, "get", "pods", "-l", "app=kubecast-app", "-o", "json")
    )
    lifecycle = []
    for pod in pods["items"]:
        lifecycle.append(
            dict(
                created=pod["metadata"]["creationTimestamp"],
                started=pod["status"].get("startTime"),
                transitions={
                    c["type"]: c.get("lastTransitionTime")
                    for c in pod["status"]["conditions"]
                    if c["status"] == "True"
                },
            )
        )
    (folder / "readiness.json").write_text(json.dumps(lifecycle, indent=2))
    fetch = "import urllib.request as u;print(u.urlopen('http://127.0.0.1:8000/api/v1/cluster',timeout=5).read().decode())"
    (folder / "observations.json").write_text(
        kube(
            "-n",
            SYSTEM,
            "exec",
            "deployment/kubecast-brain",
            "--",
            "python",
            "-c",
            fetch,
        )
    )
    summarize(folder, expected)


if __name__ == "__main__":
    os.chdir(ROOT)
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            print("Expected requests:", generate(Path(tmp)))
        for tool in ["docker", "kubectl", "kind", "bash"]:
            print(tool, shutil.which(tool) or "MISSING")
        sys.exit()
    out = ROOT / "results/runs" / time.strftime("mac-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print("Evidence directory", out, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        run(out, Path(tmp) / "config")
    print("Evidence ZIP:", shutil.make_archive(str(out), "zip", out))
