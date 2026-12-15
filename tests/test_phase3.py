import numpy as np
from phase3.study import capacity, features, TRAIN
from phase3.control import simulate, plan


def test_causal():
    a = np.arange(20160, dtype=float)
    b = a.copy()
    b[TRAIN:] *= 100
    assert capacity(a) == capacity(b)
    for h in (3, 5, 10, 15, 30):
        assert features(a, h)[:TRAIN].equals(features(b, h)[:TRAIN])


def test_delay():
    demand = np.full(8, 12.0)
    rows = simulate(demand, demand, demand, "Readiness", np.full(8, 3))
    assert list(rows[:4, 0]) == [8, 8, 8, 12]
    assert list(rows[:4, 1]) == [0, 4, 4, 0]
    assert np.all(rows[:, 0] + rows[:, 1] == rows[:, 2])
    assert plan("Readiness", 1, 1, 1, 5, 4, 8) == 5
    assert plan("Readiness", 1, 1, 1, 5, 5, 8) == 4
    assert plan("SafeQ", 50, 1, 1, 5, 5, 8) == 20


def test_telemetry(monkeypatch):
    import time
    from fastapi.testclient import TestClient
    from phase3 import api
    from collections import deque

    monkeypatch.setattr(api, "buffer", deque(maxlen=240))
    monkeypatch.setattr(api, "live", False)
    client = TestClient(api.app)
    assert client.get("/api/v1/cluster").status_code == 503
    payload = dict(completed=120, seconds=15, ready=1, current=2, timestamp=time.time(), dry_run=True)
    path = "/api/v1/observe"
    assert client.post(path, json=payload).status_code == 409
    monkeypatch.setattr(api, "live", True)
    frame = client.post(path, json=payload).json()
    assert frame["rpm"] == 480 and frame["rps"] == 8
    assert client.post(path, json=payload).status_code == 409
    assert client.get("/api/v1/cluster").json() == [frame]
    assert client.post(path, json=dict(payload, seconds=0)).status_code == 422
    monkeypatch.setattr(api.time, "time", lambda: payload["timestamp"]+40)
    assert client.get("/api/v1/cluster").status_code == 503


def test_delayed_selection():
    from phase3.sequence import choose
    y = np.zeros(20)
    candidates = np.ones((20, 2, 6))
    candidates[:, 1] = 0
    _, chosen = choose(y, candidates, 10)
    assert not chosen[:10].any() and chosen[10:].all()


def test_safety_budget():
    load = np.full(20, 9.)
    results = simulate(load, load, load, "Budget", np.full(20, 2))
    assert results[0, 3] == 10
    assert np.all(results[:, 0]+results[:, 1] == results[:, 2])
