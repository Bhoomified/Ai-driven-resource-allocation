"""Serve minute t before making a decision. Pending pods consume resources."""

import math
import numpy as np

POLICIES = [
    "Static",
    "Reactive",
    "Median",
    "Upper",
    "Readiness",
    "Untrained",
    "SafeQ",
    "Q",
    "HPA-proxy",
    "Oracle",
    "Budget",
    "Raw90",
]


def plan(policy, demand, median, upper, current, ready, stable, margin=0):
    floor = max(1, math.ceil(demand))
    if policy == "Static":
        return 8
    if policy == "HPA-proxy":
        utilization = min(demand / max(1, ready), 1)
        if abs(utilization / 0.7 - 1) <= 0.1:
            return current
        target = max(1, min(20, math.ceil(ready * utilization / 0.7)))
        return current if target < current and stable < 5 else target
    if policy == "Q":
        return min(20, max(1, math.ceil(upper) + margin))
    if policy == "Reactive":
        return min(20, math.ceil(demand / 0.8) or 1)
    if policy in ("Median", "Upper", "Raw90"):
        return min(20, max(floor, math.ceil(median if policy == "Median" else upper)))
    if policy not in POLICIES:
        raise ValueError(policy)
    want = min(20, max(floor, math.ceil(upper) + margin))
    if want < current:
        if ready < current or stable < 5:
            return current
        return max(current - 1, want)
    return want


def simulate(load, median, upper, policy, delays, table=None, rng=None):
    current = ready = 8
    pending, rows = [], []
    stable = 0
    previous = None
    change = 0
    misses = 0
    for t, (y, mid, high) in enumerate(zip(load, median, upper, strict=True)):
        ready += pending.count(t)
        pending = [due for due in pending if due > t]
        shortage = max(0.0, y - ready)
        state = (
            int(y > ready),
            int(high > current),
            int(bool(pending)),
            int(high - mid > 1),
        )
        action = 0
        if policy == "Budget":
            misses += int(shortage > 0)
            if t >= 60:
                misses -= int(rows[t - 60][4] > 0)
            action = int(misses > 0.05 * min(t + 1, 60))
        if policy in ("SafeQ", "Q"):
            if previous is not None and rng is not None:
                reward = -100 * int(shortage > 0) - 10 * shortage - current - 2 * change
                table[previous] += 0.1 * (
                    reward + 0.9 * table[state].max() - table[previous]
                )
            action = int(table[state].argmax())
            if rng is not None and rng.random() < 0.15:
                action = int(rng.integers(3))
            previous = (*state, action)
        target = plan(policy, y, mid, high, current, ready, stable, action)
        change = abs(target - current)
        rows.append((ready, len(pending), current, target, shortage, change))
        stable = 0 if change else stable + 1
        if target > current:
            pending.extend([t + int(delays[t])] * (target - current))
        elif target < current:
            pending.sort()
            pending = pending[: max(0, target - ready)]
            ready = min(ready, target)
        current = target
    return np.asarray(rows)


def learn(train, policy="SafeQ"):
    table = np.zeros((2, 2, 2, 2, 3))
    rng = np.random.default_rng(42)
    # Causal persistence with a rolling positive surprise margin during training.
    margin = np.maximum(0, train - np.r_[train[0], train[:-1]])
    upper = train + np.convolve(margin, np.ones(15) / 15)[: len(train)]
    for _ in range(4):
        simulate(
            train, train, upper, policy, rng.integers(2, 4, len(train)), table, rng
        )
    return table
