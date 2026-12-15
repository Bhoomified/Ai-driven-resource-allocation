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
