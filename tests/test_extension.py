import numpy as np
import pandas as pd
import pytest
from phase3.datasets import frame, nasa, synthetic


def test_invalid_time():
    with pytest.raises(ValueError):
        frame("azure2019", "a", [pd.Timestamp("2020-01-01")] * 2, [1, 2])
    assert synthetic().target_value.isna().sum() == 15


def test_access_log():
    rows = nasa(
        [
            'host [01/Jul/1995:00:00:00 -0400] "GET /" 500 3',
            'host [01/Jul/1995:00:02:00 -0400] "GET /" 200 1',
        ]
    )
    assert rows.errors.sum() == 1 and np.isnan(rows.target_value[1])


def test_transfer_causality():
    from phase3.forecasting import sample, adaptive

    y = np.arange(3000.0)
    later = y.copy()
    later[2000:] *= 5
    assert np.array_equal(sample(y, 10, 0, 2000)[0], sample(later, 10, 0, 2000)[0])
    p = np.random.default_rng(1).random((3000, 3, 6))
    assert np.array_equal(adaptive(y, p, 10)[:2010], adaptive(later, p, 10)[:2010])


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_reopen(tmp_path, engine):
    from phase3.storage import Store

    s = Store(engine, tmp_path)
    s.put([(1, 2.0, 3.0), (2, 5.0, 6.0)])
    s.close()
    s.open()
    assert s.aggregate(1, 2) == (1, 2.0)
    s.close()


def test_guard():
    from phase3.capacity import guard

    assert guard(5, 10, 48, 60)[0] == 5
    assert guard(5, 1, None, 60)[0] == 5
    assert guard(5, 30, 10, 60, 40) == (20, 58, "normal")


def test_cpu_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from phase3.benchmarks import service

    monkeypatch.setattr(service, "KIND", "compute")
    with TestClient(service.app) as client:
        assert client.get("/work?i=1").json()["operation_ms"] > 0
        assert client.get("/work?i=-1").status_code == 422


def test_two_lead_calibration_waits_for_target():
    from phase3.benchmarks.policies import path_bound

    y = np.arange(150.0)
    altered = y.copy()
    altered[90:] *= 10
    one = np.ones(145)
    assert np.array_equal(
        path_bound(y, one, one)[:90], path_bound(altered, one, one)[:90]
    )


def test_pod_export():
    from scripts.measure_cluster import rows

    pod = dict(
        metadata=dict(uid="pod1", creationTimestamp="start"),
        status=dict(
            phase="Running",
            conditions=[dict(type="Ready", status="False", lastTransitionTime="later")],
        ),
    )
    assert list(rows({"items": [pod]}, "now"))[0][5] is None


def test_archived_evidence():
    import json
    from phase3.datasets import ROOT, digest

    folder = ROOT / "results/extension"
    for name, checksum in json.loads((folder / "extension.json").read_text())[
        "files"
    ].items():
        assert digest(folder / name) == checksum
    scores = pd.read_csv(folder / "models.csv")
    assert not scores.duplicated(
        ["source", "setting", "workload", "model", "horizon"]
    ).any()
    assert set(scores[scores.setting == "held-out"].workload) == {
        f"azure_extra{i:02}" for i in range(20)
    }
    assert "Adaptive" not in scores[scores.setting == "zero-shot"].model.values
    assert len(pd.read_csv(folder / "policies.csv")) == 2100
