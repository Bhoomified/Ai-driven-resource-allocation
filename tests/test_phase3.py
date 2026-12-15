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
    demand = np.full(8, 12.)
    rows = simulate(demand, demand, demand, "Readiness", np.full(8, 3))
    assert list(rows[:4, 0]) == [8, 8, 8, 12]
    assert list(rows[:4, 1]) == [0, 4, 4, 0]
    assert np.all(rows[:, 0]+rows[:, 1] == rows[:, 2])
    assert plan("Readiness", 1, 1, 1, 5, 4, 8) == 5
    assert plan("Readiness", 1, 1, 1, 5, 5, 8) == 4
    assert plan("SafeQ", 50, 1, 1, 5, 5, 8) == 20
