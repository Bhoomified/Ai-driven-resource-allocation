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
