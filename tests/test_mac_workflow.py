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
