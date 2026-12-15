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
