"""Paired local kind experiment with native HPA and the repository ridge policy."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3.shadow import recommend  # noqa: E402

APP = "kubecast-app"
MS = "https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.8.0/components.yaml"
DIGEST = "ff64d1a13b9ac3b0635f0dd985815fb44c23eed4706c04e5db1daadf6bc0a83b"


def call(*args, data=None):
    return subprocess.run(
        args, input=data, stdout=subprocess.PIPE, text=True, check=True, timeout=240
    ).stdout.strip()


def repair_metrics(k):
    """Local single-node kind only. Verify the node route before changing networking."""
    node = "kubecast-lab-control-plane"
    system = ("-n", "kube-system")
    deploy = "deployment/metrics-server"
    addresses = json.loads(k("get", "node", node, "-o", "json"))["status"]["addresses"]
    ips = {a["address"] for a in addresses if a["type"] == "InternalIP"}
    networks = json.loads(
        call(
            "docker", "inspect", "--format", "{{json .NetworkSettings.Networks}}", node
        )
    )
    actual = {n["IPAddress"] for n in networks.values()}
    print("Node IPs", ips, "Docker IPs", actual, flush=True)
    if not ips.intersection(actual):
        raise SystemExit(
            "Node IP mismatch. No changes made. Check the kind Docker network."
        )
    try:
        raw = k(
            "get",
            "--raw=/api/v1/nodes/" + node + "/proxy/metrics/resource",
            "--request-timeout=12s",
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise SystemExit(
            "API server cannot read kubelet metrics. No changes made. Check docker stats --no-stream."
        ) from None
    if "node_cpu_usage_seconds_total" not in raw:
        raise SystemExit("No node CPU samples from kubelet. No changes made.")
    print("Kubelet CPU samples available through API server", flush=True)
    obj = json.loads(k(*system, "get", deploy, "-o", "json"))
    spec = obj["spec"]["template"]["spec"]
    if spec.get("hostNetwork"):
        print("Already using node networking")
        return
    c = spec["containers"][0]
    if (
        len(spec["containers"]) != 1
        or c["image"] != "registry.k8s.io/metrics-server/metrics-server:v0.8.0"
        or "--secure-port=10250" not in c["args"]
        or c["ports"][0]["name"] != "https"
        or c["ports"][0]["containerPort"] != 10250
    ):
        raise SystemExit("Unexpected Metrics Server deployment. No changes made.")
    base = "/spec/template/spec/"
    changes = {
        "hostNetwork": True,
        "dnsPolicy": "ClusterFirstWithHostNet",
        "containers/0/args/"
        + str(c["args"].index("--secure-port=10250")): "--secure-port=10443",
        "containers/0/ports/0/containerPort": 10443,
        "containers/0/livenessProbe/timeoutSeconds": 5,
        "containers/0/readinessProbe/timeoutSeconds": 5,
    }
    patch = [
        dict(
            op="test",
            path="/metadata/resourceVersion",
            value=obj["metadata"]["resourceVersion"],
        )
    ]
    patch.extend(
        dict(op="add", path=base + path, value=value) for path, value in changes.items()
    )
    print("Moving lab Metrics Server to node networking on port 10443", flush=True)
    k(*system, "patch", deploy, "--type=json", "-p", json.dumps(patch))
    k(*system, "rollout", "status", deploy, "--timeout=120s")


def metrics(k, install):
    if not k(
        "get",
        "apiservice",
        "v1beta1.metrics.k8s.io",
        "--ignore-not-found",
        "-o",
        "name",
    ):
        if not install:
            raise RuntimeError("Retry with --install-metrics for this local kind lab")
        raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "60", MS])
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise RuntimeError("Metrics Server manifest checksum mismatch")
        # kind kubelet serving certificates lack the IP SAN.
        k(
            "create",
            "-f",
            "-",
            data=raw.decode().replace(
                "- --secure-port=10250",
                "- --kubelet-insecure-tls\n        - --secure-port=10250",
            ),
        )
    k(
        "wait",
        "--for=condition=Available",
        "apiservice/v1beta1.metrics.k8s.io",
        "--timeout=180s",
    )


def workload(out):
    with (ROOT / "data/processed/azure_app1.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["ts"] >= "2019-07-26 00:00"][:24]
    if len(rows) != 24:
        raise ValueError("Missing trace")
    counts = []
    with (out / "trace.csv").open("w") as f:
        f.write("ts,y\n")
        for i, r in enumerate(rows):
            n = round(float(r["y"]) * (0.011 if 13 <= i < 21 else 0.004))
            counts.append(n)
            f.write(f"{r['ts']},{n}\n")
    return counts


def manifests(ns):
    def render(path, expected, image):
        template = (ROOT / path).read_text()
        field = "  namespace: kubecast-demo"
        if template.splitlines().count(field) != expected:
            raise ValueError(f"Unexpected namespaces in {path}")
        if [
            line.strip()
            for line in template.splitlines()
            if line.strip().startswith("image:")
        ] != [f"image: {image}"]:
            raise ValueError(f"Unexpected image in {path}")
        return (
            "\n".join(
                f"  namespace: {ns}" if line == field else line
                for line in template.splitlines()
            )
            + "\n"
        )

    app = render("deploy/20-app.yaml", 2, "kubecast-demo-app:dev")
    load = render("deploy/50-loadgen.yaml", 1, "kubecast-loadgen:dev")
    load = load.replace(
        '"--scale=0.02"',
        f'"--scale=1", "--namespace={ns}", "--url=http://kubecast-app:8080"',
    )
    if '--scale=1"' not in load:
        raise ValueError("Unexpected manifests")
    return app, load


def summarize(folder, counts, frames):
    with (folder / "requests.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != sum(counts) or any(
        sum(int(r["step"]) == i for r in rows) != n for i, n in enumerate(counts)
    ):
        raise ValueError("Incomplete replay")
    good = sorted(float(r["latency_ms"]) for r in rows if r["status"] == "200")
    return dict(
        attempts=len(rows),
        successful=len(good),
        failed=len(rows) - len(good),
        p95_success_ms=good[math.ceil(0.95 * len(good)) - 1] if good else None,
        peak_requested=max(f["current"] for f in frames),
        peak_ready=max(f["ready"] for f in frames),
        sampled_ready_replica_seconds=round(
            sum(
                (b["elapsed"] - a["elapsed"]) * a["ready"]
                for a, b in zip(frames, frames[1:])
            ),
            1,
        ),
    )


def diagnostics(k, ns, folder, error):
    commands = [
        ("-n", ns, "get", "deployment,rs,pods", "-o", "wide"),
        ("-n", ns, "get", "events", "--sort-by=.metadata.creationTimestamp"),
        ("-n", ns, "logs", "-l", "app=kubecast-app", "--tail=20"),
        ("-n", "kube-system", "get", "pods"),
        (
            "-n",
            "kube-system",
            "get",
            "lease",
            "kube-controller-manager",
            "kube-scheduler",
            "-o",
            "custom-columns=NAME:.metadata.name,RENEWED:.spec.renewTime",
        ),
        ("describe", "namespace", ns),
    ]
    with (folder / "diagnostics.txt").open("w") as report:
        print(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ns, error, file=report
        )
        for cmd in commands:
            print(" ".join(cmd), file=report)
            try:
                value = k(*cmd, "--request-timeout=6s")
                print(value, file=report)
                if "events" in cmd or "deployment,rs,pods" in cmd:
                    print(value[-1500:], flush=True)
            except (OSError, subprocess.SubprocessError) as exc:
                print(exc, file=report)


def preflight(k):
    print("Checking the lab control plane and local images", flush=True)
    pods = json.loads(
        k("-n", "kube-system", "get", "pods", "-o", "json", "--request-timeout=15s")
    )["items"]
    for prefix in ("kube-controller-manager-", "kube-scheduler-", "coredns-"):
        if not any(
            p["metadata"]["name"].startswith(prefix)
            and any(
                c["type"] == "Ready" and c["status"] == "True"
                for c in p["status"].get("conditions", [])
            )
            for p in pods
        ):
            raise RuntimeError(prefix.rstrip("-") + " is not ready")
    node = "kubecast-lab-control-plane"
    images = json.loads(call("docker", "exec", node, "crictl", "images", "-o", "json"))
    tags = {
        t.split("/")[-1]
        for image in images["images"]
        for t in image.get("repoTags") or []
    }
    for tag in ("kubecast-demo-app:dev", "kubecast-loadgen:dev"):
        if tag not in tags:
            print("Reloading missing local image", tag, flush=True)
            call("kind", "load", "docker-image", tag, "--name", "kubecast-lab")


def restore_hpa(source, out, counts):
    """Copy only validated baseline files into a new run."""
    import zipfile

    folder = out / "hpa"
    with zipfile.ZipFile(source) as archive:

        def read(name):
            if archive.getinfo(name).file_size > 2_000_000:
                raise ValueError("Oversized baseline file")
            return archive.read(name)

        if read("trace.csv") != (out / "trace.csv").read_bytes():
            raise ValueError("Baseline workload differs")
        frames = json.loads(read("hpa/frames.json"))
        if not frames or not any(f["hpa"].get("currentMetrics") for f in frames[2:]):
            raise ValueError("No HPA metrics")
        folder.mkdir()
        for name in ("requests.csv", "frames.json"):
            (folder / name).write_bytes(read("hpa/" + name))
        summary = summarize(folder, counts, frames)
        if summary != json.loads(read("summary.json"))["hpa"]:
            raise ValueError("Baseline summary mismatch")
    (out / "baseline.json").write_text(
        json.dumps(dict(source=source.name, separate_runs=True))
    )
    return summary


def sample(run, *args):
    """Retry transient reads only. Never retry a scale write."""
    for attempt in range(3):
        try:
            return (
                run(*args, "--request-timeout=5s")
                if args[0] != "exec"
                else run("--request-timeout=5s", *args)
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            print("Retrying Kubernetes read", args[0], flush=True)
            time.sleep(1)


def trial(k, policy, folder, counts, trace):
    folder.mkdir()
    ns = "kc-" + policy + "-" + secrets.token_hex(4)

    def run(*args, **kwargs):
        return k("-n", ns, *args, **kwargs)

    def status(resource):
        return json.loads(run("get", resource, APP, "-o", "json"))["status"]

    app, load = manifests(ns)
    print("Starting", policy, ns, flush=True)
    k("create", "namespace", ns)
    try:
        run("create", "-f", "-", data=app)
        run(
            "create",
            "configmap",
            "loadgen-trace",
            "--from-file=trace.csv=" + str(trace),
        )
        print("Waiting for the app deployment (up to 180s)", flush=True)
        run("rollout", "status", "deployment/" + APP, "--timeout=180s")
        if policy == "hpa":
            run(
                "create",
                "-f",
                "-",
                data=json.dumps(
                    {
                        "apiVersion": "autoscaling/v2",
                        "kind": "HorizontalPodAutoscaler",
                        "metadata": {"name": APP},
                        "spec": {
                            "scaleTargetRef": {
                                "apiVersion": "apps/v1",
                                "kind": "Deployment",
                                "name": APP,
                            },
                            "minReplicas": 1,
                            "maxReplicas": 3,
                            "metrics": [
                                {
                                    "type": "Resource",
                                    "resource": {
                                        "name": "cpu",
                                        "target": {
                                            "type": "Utilization",
                                            "averageUtilization": 70,
                                        },
                                    },
                                }
                            ],
                        },
                    }
                ),
            )
        time.sleep(45)
        if policy == "hpa" and not status("hpa").get("currentMetrics"):
            raise RuntimeError("HPA CPU metrics unavailable")
        run("create", "-f", "-", data=load)
        run("wait", "--for=condition=Ready", "pod/loadgen", "--timeout=120s")
        frames = []
        prev = 0
        read = (
            "import urllib.request as u;print(next(x.split()[1] for x in "
            "u.urlopen('http://127.0.0.1:9100/metrics',timeout=3).read().decode().splitlines() "
            "if x.startswith('loadgen_requests_sent_total ')))"
        )
        for attempt in range(15):
            try:
                run("exec", "loadgen", "--", "python", "-c", read)
                break
            except subprocess.CalledProcessError:
                if attempt == 14:
                    raise
                time.sleep(2)
        start = time.monotonic()
        for i in range(32):
            time.sleep(max(0, start + i * 15 - time.monotonic()))
            sent = int(
                float(sample(run, "exec", "loadgen", "--", "python", "-c", read))
            )
            now = time.monotonic()
            dep = json.loads(sample(run, "get", "deployment", APP, "-o", "json"))
            current = dep["spec"]["replicas"]
            f = dict(
                elapsed=round(now - start, 2),
                timestamp=time.time(),
                seconds=15,
                ready=dep["status"].get("readyReplicas", 0),
                current=current,
                offered=sent - prev,
                rps=(sent - prev) / 15,
            )
            prev = sent
            if frames and policy == "ridge":
                f.update(recommend(frames[1:] + [f], 4, 3))
            if policy == "hpa":
                f["hpa"] = status("hpa")
            frames.append(f)
            (folder / "frames.json").write_text(json.dumps(frames, indent=2))
            print(
                policy,
                i,
                "sent",
                sent,
                "ready",
                f["ready"],
                "target",
                current,
                flush=True,
            )
            if "done, results in" in sample(run, "logs", "loadgen"):
                break
            target = f.get("shadow_desired")
            if target and target != current:
                run(
                    "scale",
                    "deployment/" + APP,
                    f"--replicas={target}",
                    f"--current-replicas={current}",
                )
        else:
            raise RuntimeError("Replay timeout")
        (folder / "requests.csv").write_text(
            run("exec", "loadgen", "--", "cat", "/results/run/requests.csv") + "\n"
        )
        result = summarize(folder, counts, frames)
        if policy == "ridge" and not any(f.get("shadow_desired") for f in frames):
            raise RuntimeError("No ridge decisions")
        if policy == "hpa" and not any(
            f["hpa"].get("currentMetrics") for f in frames[2:]
        ):
            raise RuntimeError("No CPU metrics during replay")
        return result
    except Exception as exc:
        print("Trial failed. Saving diagnostics before cleanup", flush=True)
        diagnostics(k, ns, folder, exc)
        raise
    finally:
        failed = sys.exc_info()[0] is not None
        print("Removing temporary namespace", ns, flush=True)
        try:
            k(
                "delete",
                "namespace",
                ns,
                "--ignore-not-found",
                *(
                    ["--wait=false", "--request-timeout=10s"]
                    if failed
                    else ["--timeout=120s"]
                ),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            (folder / "cleanup-error.txt").write_text(str(exc))
            print("Check namespace cleanup:", ns, flush=True)
            if not failed:
                diagnostics(k, ns, folder, exc)
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-metrics", action="store_true")
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--ridge-first", action="store_true")
    order.add_argument("--resume-hpa", type=Path, metavar="ZIP")
    parser.add_argument("--repair-metrics", action="store_true")
    args = parser.parse_args()
    os.environ["KIND_EXPERIMENTAL_PROVIDER"] = "docker"
    endpoint = call(
        "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
    )
    if not os.getenv("DOCKER_HOST", endpoint).startswith("unix://"):
        raise SystemExit("Local Docker required")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "config"
        config.write_text(
            call("kind", "get", "kubeconfig", "--name", "kubecast-lab") + "\n"
        )

        def k(*a, **kw):
            return call(
                "kubectl",
                "--kubeconfig",
                str(config),
                "--context",
                "kind-kubecast-lab",
                *a,
                **kw,
            )

        if k("get", "nodes", "-o", "name") != "node/kubecast-lab-control-plane":
            raise SystemExit("Expected single-node kubecast-lab")
        if args.resume_hpa:
            pending = k("get", "namespaces", "-o", "name", "--request-timeout=10s")
            for name in pending.splitlines():
                if name.startswith(("namespace/kc-ridge-", "namespace/kc-hpa-")):
                    raise SystemExit(
                        f"Previous trial still present: {name}. Check cleanup before resuming."
                    )
        else:
            try:
                if args.repair_metrics:
                    try:
                        k("top", "nodes", "--request-timeout=10s")
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        repair_metrics(k)
                metrics(k, args.install_metrics)
                print(k("top", "nodes", "--request-timeout=15s"), flush=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                for command in [
                    ("get", "apiservice", "v1beta1.metrics.k8s.io"),
                    (
                        "-n",
                        "kube-system",
                        "logs",
                        "deployment/metrics-server",
                        "--tail=8",
                    ),
                ]:
                    try:
                        print(k(*command, "--request-timeout=10s"))
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        pass
                raise SystemExit(
                    "Metrics unavailable. Comparison has not started."
                ) from None
        out = ROOT / "results/runs" / time.strftime("compare-%Y%m%d-%H%M%S")
        out.mkdir(parents=True)
        counts = workload(out)
        results = {}
        try:
            try:
                preflight(k)
            except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                diagnostics(k, "kubecast-demo", out, exc)
                raise
            policies = ["ridge", "hpa"] if args.ridge_first else ["hpa", "ridge"]
            if args.resume_hpa:
                results["hpa"] = restore_hpa(args.resume_hpa, out, counts)
                print("Verified HPA baseline. Running Ridge only.", flush=True)
                policies = ["ridge"]
            for policy in policies:
                results[policy] = trial(
                    k, policy, out / policy, counts, out / "trace.csv"
                )
                (out / "summary.json").write_text(json.dumps(results, indent=2))
                print(results[policy], flush=True)
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            raise SystemExit(f"Comparison stopped: {exc}") from None
        finally:
            suffix = "" if len(results) == 2 else "-incomplete"
            print(shutil.make_archive(str(out) + suffix, "zip", out))


if __name__ == "__main__":
    main()
