import gzip
import io
import json
import tarfile

from scripts import mac_validation, optional_traces


def test_mac_results(tmp_path):
    assert mac_validation.generate(tmp_path) == 2948
    (tmp_path / "requests.csv").write_text("status,latency_ms\n200,8\n503,14\n")
    (tmp_path / "observations.json").write_text(
        json.dumps([dict(dry_run=True, shadow_desired=3)])
    )
    mac_validation.summarize(tmp_path, 2)
    assert json.loads((tmp_path / "summary.json").read_text())["successful"] == 1


def test_source_formats(tmp_path):
    log = tmp_path / "nasa.gz"
    log.write_bytes(
        gzip.compress(b'host [01/Jul/1995:00:00:15 -0400] "GET / HTTP/1.0" 404 0\n')
    )
    assert list(optional_traces.nasa(log)) == [
        dict(minute_utc="1995-07-01T04:00:00+00:00", requests=1, errors=1)
    ]
    rows = b"timestamp,nodeid,cpu_utilization,memory_utilization\n60000,A,0.2,0.4\n60000,B,0.6,0.8\n"
    with tarfile.open(tmp_path / "node.tar.gz", "w:gz") as tar:
        entry = tarfile.TarInfo("node.csv")
        entry.size = len(rows)
        tar.addfile(entry, io.BytesIO(rows))
    result = list(optional_traces.alibaba(tmp_path / "node.tar.gz"))
    assert result[0]["nodes"] == 2 and result[0]["cpu_utilization"] == 0.4


def test_download_limits(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    import pytest

    monkeypatch.setattr(optional_traces, "ROOT", tmp_path)
    limits = []

    def oversized(cmd, check):
        limits.append(int(cmd[cmd.index("--max-filesize") + 1]))
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"incomplete")
        raise subprocess.CalledProcessError(63, cmd)

    monkeypatch.setattr(subprocess, "run", oversized)
    for name, limit in [("alibaba", None), ("nasa", None), ("alibaba", 4096)]:
        with pytest.raises(SystemExit, match="--max-mib"):
            optional_traces.fetch(name, limit)
    assert limits == [m * 1024**2 for m in (2048, 256, 4096)]
    assert not list((tmp_path / "data/raw").iterdir())


def test_resume_checks_live_operator_before_load(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(mac_validation.os, "environ", {})
    calls = []
    env = []

    def output(args, **kwargs):
        if args[0] == "docker":
            return "unix:///docker.sock"
        if args[0] == "kind":
            return "kubecast-lab"
        if "deployment/kubecast-operator" in args:
            container = dict(name="operator", env=env)
            return json.dumps(dict(spec=dict(template=dict(spec=dict(containers=[container])))))
        if "pod/loadgen" in args:
            return "pod/loadgen"
        return ""

    monkeypatch.setattr(mac_validation.subprocess, "check_output", output)
    monkeypatch.setattr(mac_validation.subprocess, "run", lambda args, **kwargs: calls.append(args))
    with pytest.raises(SystemExit, match="dry-run"):
        mac_validation.run(tmp_path, tmp_path / "config", resume=True)
    env.append(dict(name="DRY_RUN", value="1"))
    with pytest.raises(SystemExit, match="Existing loadgen"):
        mac_validation.run(tmp_path, tmp_path / "config", resume=True)
    assert all(args[0] == "docker" or args[1] == "export" for args in calls)


def test_light_replay_preserves_trace(tmp_path):
    mac_validation.generate(tmp_path)
    trace = (tmp_path / "trace.csv").read_bytes()
    assert mac_validation.generate(tmp_path, 0.004) == 590
    assert trace == (tmp_path / "trace.csv").read_bytes()
