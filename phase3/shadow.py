"""Observe-only policy for compressed trace replay. No cluster write access."""

import json
import math
from pathlib import Path

MODELS = json.loads(Path(__file__).with_suffix(".json").read_text())


def upper(window, h):
    m = MODELS[str(h)]
    scale = max(1.0, sum(window) / 12)
    features = [v / scale for v in window] + [1.0]
    prediction = sum(w * x for w, x in zip(m["weights"], features, strict=True))
    return scale * max(0.0, prediction + m["offset"])


def forecast(history, interval):
    # Only use the contiguous suffix after the latest missing observation.
    y = []
    last = None
    for f in reversed(history):
        if f["offered"] is None or f["seconds"] != interval:
            break
        if (
            last is not None
            and not 0.5 * interval <= last - f["timestamp"] <= 1.5 * interval
        ):
            break
        y.append(f["offered"] / interval)
        last = f["timestamp"]
    y.reverse()
    if len(y) < 12:
        return None
    scores = []
    for t in range(max(11, len(y) - 125), len(y) - 5):
        w = y[t - 11 : t + 1]
        scores.append(max(y[t + h] - upper(w, h) for h in (1, 5)))
    margin = (
        max(0.0, sorted(scores)[math.ceil(0.9 * len(scores)) - 1])
        if len(scores) >= 30
        else 0.0
    )
    return dict(
        q90_step1=upper(y[-12:], 1),
        q90_step5=upper(y[-12:], 5),
        margin_rps=margin,
        settled=len(scores),
    )


def recommend(frames, capacity_rps, maximum):
    current = frames[-1]
    f = forecast(frames, current["seconds"])
    if not f:
        return dict(
            shadow_state="waiting for 12 consecutive offered counts",
            shadow_desired=None,
        )
    peak = max(f["q90_step1"], f["q90_step5"]) + f["margin_rps"]
    floor = max(current["rps"], current["offered"] / current["seconds"])
    target = max(1, min(maximum, math.ceil(max(peak, floor) / capacity_rps)))
    if target < current["current"]:
        stable = all(
            x["ready"] == x["current"] == current["current"] for x in frames[-6:]
        )
        target = current["current"] - int(stable)
    return dict(**f, shadow_state="ridge replay", shadow_desired=target)
