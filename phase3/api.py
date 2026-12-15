import os
import time
import math
import threading
from phase3.shadow import recommend
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from prometheus_client import Gauge, make_asgi_app
from pydantic import BaseModel, Field

app = FastAPI()
page = Path(__file__).resolve().parents[1] / "results/phase3/dashboard.html"
app.mount("/metrics", make_asgi_app())
seen = Gauge("kubecast_observed_timestamp_seconds", "Last successful observation")
rpm = Gauge("kubecast_completed_rpm", "Estimated completed requests per wall minute")
buffer = deque(maxlen=240)
lock = threading.Lock()
live = os.getenv("MODE", "replay") == "live"
capacity = float(os.getenv("CAPACITY_PER_POD", "60"))
maximum = int(os.getenv("MAX_PODS", "10"))


class Observation(BaseModel):
    completed: float = Field(ge=0, allow_inf_nan=False)
    seconds: int = Field(ge=5, le=300)
    ready: int = Field(ge=0)
    current: int = Field(ge=1)
    timestamp: float = Field(allow_inf_nan=False)
    dry_run: bool
    offered: float | None = Field(None, ge=0, allow_inf_nan=False)
    received: float | None = Field(None, ge=0, allow_inf_nan=False)
    successful: float | None = Field(None, ge=0, allow_inf_nan=False)
    failed: float | None = Field(None, ge=0, allow_inf_nan=False)
    p50_ms: float | None = Field(None, ge=0, allow_inf_nan=False)
    p95_ms: float | None = Field(None, ge=0, allow_inf_nan=False)
    p99_ms: float | None = Field(None, ge=0, allow_inf_nan=False)


@app.get("/")
def dashboard():
    return FileResponse(page)


@app.get("/healthz")
def health():
    if not page.is_file():
        raise HTTPException(503, "Run python -m phase3.export")
    return {"mode": "live" if live else "replay"}


@app.get("/api/v1/cluster")
def history():
    with lock:
        if (
            not live
            or not buffer
            or time.time() - buffer[-1]["timestamp"] > 2 * buffer[-1]["seconds"]
        ):
            raise HTTPException(503, "No fresh cluster observations")
        return list(buffer)


@app.post("/api/v1/observe")
def observe(o: Observation):
    if not live:
        raise HTTPException(409, "Replay only")
    with lock:
        if not -2 <= time.time() - o.timestamp <= o.seconds or (
            buffer and o.timestamp <= buffer[-1]["timestamp"]
        ):
            raise HTTPException(409, "Stale or duplicate observation")
        rate = o.completed / o.seconds
        # Conservative recent peak fallback. Capacity is per 15 seconds.
        peak = max(
            [rate]
            + [
                f["rps"]
                for f in list(buffer)[-4:]
                if o.timestamp - f["timestamp"] < 5 * o.seconds
            ]
        )
        want = min(maximum, max(1, math.ceil(15 * peak / capacity)))
        if want < o.current:
            stable = len(buffer) >= 5 and all(
                f["current"] == o.current
                and f["ready"] == o.current
                and o.timestamp - f["timestamp"] <= 6 * o.seconds
                for f in list(buffer)[-5:]
            )
            want = o.current - 1 if stable and o.ready == o.current else o.current
        frame = dict(
            **o.model_dump(),
            source="prometheus",
            rps=rate,
            rpm=60 * rate,
            desired=want,
            controller="recent peak fallback",
        )
        frame.update(recommend([*buffer, frame], capacity / 15, maximum))
        buffer.append(frame)
        seen.set(o.timestamp)
        rpm.set(frame["rpm"])
        return frame
