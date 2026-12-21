import numpy as np
from phase3.benchmarks.external import windows


def test_elb_windows():
    y = np.arange(400.0, dtype=float)
    y[330] = np.nan
    x, a, scale, t = windows(y, 2, 300, 399)
    assert np.all((t < 328) | (t > 359))
    assert max(t) + 2 < 399
    np.testing.assert_allclose(a * scale, y[t + 2])
    np.testing.assert_allclose(x[:, 30] * scale, y[t - 288 + 2])
    y[399] = np.inf
    np.testing.assert_equal(x, windows(y, 2, 300, 399)[0])


def test_shadow_requires_mature_observations():
    from phase3.shadow import recommend

    history = [
        dict(ready=1, current=1, offered=50, seconds=5, timestamp=i * 5, rps=7)
        for i in range(50)
    ]
    assert recommend(history[:11], 4, 10)["shadow_desired"] is None
    first = recommend(history[:12], 4, 10)
    assert first["settled"] == 0 and 3 <= first["shadow_desired"] <= 10
    assert recommend(history, 4, 10)["settled"] == 34
    history[-3]["offered"] = None
    assert recommend(history, 4, 10)["shadow_desired"] is None


def test_shadow_never_writes(monkeypatch):
    from phase3 import api
    from collections import deque

    monkeypatch.setattr(api, "live", True)
    monkeypatch.setattr(api, "buffer", deque(maxlen=240))
    monkeypatch.setattr(api, "capacity", 60)
    monkeypatch.setattr(api, "maximum", 10)
    for i in range(12):
        monkeypatch.setattr(api.time, "time", lambda: float(i * 5))
        row = api.observe(
            api.Observation(
                completed=1,
                offered=500,
                ready=1,
                current=1,
                seconds=5,
                timestamp=i * 5,
                dry_run=True,
            )
        )
    assert row["shadow_desired"] == 10 and row["desired"] == 1


def test_followup_accounting():
    import pandas as pd
    from phase3.datasets import ROOT

    folder = ROOT / "results/followup"
    p = pd.read_csv(folder / "profiles.csv")
    assert len(p) == 40
    assert (p.dispatched + p.client_dropped == p.offered).all()
    assert (p.completed + p.failed == p.offered).all()
    assert (p.completed <= p.dispatched).all()
    assert p.offered.sum() == 107500 and p.completed.sum() == 92572
    r = pd.read_csv(folder / "requests.csv")
    trace = pd.read_csv(ROOT / "data/processed/azure_app1.csv")
    np.testing.assert_array_equal(
        r.groupby("step").size().to_numpy(), (trace.y[:18] * 0.005).round().to_numpy()
    )
    assert r.status.eq(200).all()
    frames = pd.read_json(folder / "observations.jsonl", lines=True)
    assert frames.dry_run.all() and frames.timestamp.is_monotonic_increasing
    assert frames.shadow_desired.notna().sum() == 6
    np.testing.assert_allclose(frames.rpm, frames.completed * 60 / frames.seconds)


def test_aws_score_pairs():
    import pandas as pd
    from phase3.datasets import ROOT

    scores = pd.read_csv(ROOT / "results/followup/elb.csv")
    assert (
        len(scores) == 48 and scores.groupby("horizon_minutes").n.nunique().eq(1).all()
    )
    assert scores.coverage80.between(0, 1).all()
    np.testing.assert_allclose(scores.relative_mae * scores.naive_wape, scores.wape)
