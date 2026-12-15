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
