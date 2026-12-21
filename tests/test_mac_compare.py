import json
import pytest
from scripts import mac_compare as m


@pytest.mark.parametrize("policy", ["ridge", "hpa"])
def test_paired_trial(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    ticks = iter(range(0, 900, 15))
    monkeypatch.setattr(m.time, "time", lambda: next(ticks))
    counts = m.workload(tmp_path)
    calls = []
    i = 0

    def fake(*a, data=None):
        nonlocal i
        calls.append(a)
        if data:
            assert "namespace: kubecast-demo" not in data
        if "hpa" in a:
            return json.dumps(dict(status=dict(currentMetrics=[1])))
        if "get" in a:
            return json.dumps(dict(spec=dict(replicas=1), status=dict(readyReplicas=1)))
        if "cat" in a:
            return "status,step,latency_ms\n" + "".join(
                f"200,{j},12\n" * n for j, n in enumerate(counts)
            )
        if "exec" in a:
            value = sum(counts[: max(i - 1, 0)])
            i += 1
            return str(value)
        if "logs" in a and i >= 26:
            return "done, results in"
        return ""

    result = m.trial(fake, policy, tmp_path / policy, counts, tmp_path / "trace.csv")
    assert result["successful"] == sum(counts)
    assert any("scale" in a for a in calls) == (policy == "ridge")
    assert calls[-1][:3] == ("delete", "namespace", calls[0][2])


def test_metrics_opt_in():
    with pytest.raises(RuntimeError, match="install-metrics"):
        m.metrics(lambda *args: "", False)


@pytest.mark.parametrize("ip", ["172.20.0.2", "172.20.0.5"])
def test_lab_metrics_repair(monkeypatch, ip):
    monkeypatch.setattr(m, "call", lambda *a: json.dumps({"kind": {"IPAddress": ip}}))
    changes = []

    def k(*a):
        if "node" in a:
            return json.dumps(
                {
                    "status": {
                        "addresses": [{"type": "InternalIP", "address": "172.20.0.2"}]
                    }
                }
            )
        if "get" in a and "deployment/metrics-server" in a:
            c = dict(
                image="registry.k8s.io/metrics-server/metrics-server:v0.8.0",
                args=["--secure-port=10250"],
                ports=[dict(name="https", containerPort=10250)],
            )
            return json.dumps(
                dict(
                    metadata=dict(resourceVersion="42"),
                    spec=dict(template=dict(spec=dict(containers=[c]))),
                )
            )
        if "patch" in a:
            changes.extend(json.loads(a[-1]))
        return "node_cpu_usage_seconds_total 1"

    if ip.endswith(".5"):
        with pytest.raises(SystemExit, match="mismatch"):
            m.repair_metrics(k)
        assert not changes
    else:
        m.repair_metrics(k)
        assert changes[0]["op"] == "test"
        assert {True, 10443, "--secure-port=10443"} <= {x["value"] for x in changes}


def test_rollout_diagnostics_before_cleanup(tmp_path):
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        if "rollout" in args or "delete" in args:
            raise m.subprocess.CalledProcessError(1, args)
        return "FailedScheduling"

    with pytest.raises(m.subprocess.CalledProcessError, match="rollout"):
        m.trial(fake, "hpa", tmp_path / "hpa", [], tmp_path / "trace.csv")
    assert "FailedScheduling" in (tmp_path / "hpa/diagnostics.txt").read_text()
    assert "--wait=false" in calls[-1]
    assert sum("create" in a for a in calls) == 3


def test_reload_only_missing(monkeypatch):
    calls = []

    def fake(*args):
        calls.append(args)
        return json.dumps(
            dict(images=[dict(repoTags=["docker.io/library/kubecast-demo-app:dev"])])
        )

    monkeypatch.setattr(m, "call", fake)
    pods = [
        dict(
            metadata=dict(name=n),
            status=dict(conditions=[dict(type="Ready", status="True")]),
        )
        for n in ("kube-controller-manager-lab", "kube-scheduler-lab", "coredns-abc")
    ]
    m.preflight(lambda *args: json.dumps(dict(items=pods)))
    assert len(calls) == 2 and calls[-1][3] == "kubecast-loadgen:dev"


@pytest.mark.parametrize("ns", ["kc-hpa-b4910572", "kc-ridge-12345678"])
def test_namespace_preserves_images(ns):
    app, load = m.manifests(ns)
    assert app.splitlines().count(f"  namespace: {ns}") == 2
    assert f"  namespace: {ns}" in load.splitlines()
    assert "image: kubecast-demo-app:dev" in app
    assert "image: kubecast-loadgen:dev" in load
    assert f"--namespace={ns}" in load


def test_resume_hpa(tmp_path):
    import zipfile

    source = tmp_path / "old.zip"
    (tmp_path / "trace.csv").write_text("trace")
    frames = [
        dict(elapsed=i, ready=1, current=1, hpa=dict(currentMetrics=[1]))
        for i in range(3)
    ]
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("trace.csv", "trace")
        z.writestr("hpa/frames.json", json.dumps(frames))
        z.writestr("hpa/requests.csv", "step,status,latency_ms\n0,200,30\n")
        z.writestr(
            "summary.json",
            json.dumps(
                dict(
                    hpa=dict(
                        attempts=1,
                        successful=1,
                        failed=0,
                        peak_requested=1,
                        peak_ready=1,
                        p95_success_ms=30,
                        sampled_ready_replica_seconds=2,
                    )
                )
            ),
        )
        z.writestr("ridge/frames.json", "discard")
    assert m.restore_hpa(source, tmp_path, [1])["successful"] == 1
    assert not (tmp_path / "ridge").exists()
    (tmp_path / "trace.csv").write_text("other")
    with pytest.raises(ValueError, match="workload"):
        m.restore_hpa(source, tmp_path, [1])
