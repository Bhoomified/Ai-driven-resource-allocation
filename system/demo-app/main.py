"""Demo service that gets autoscaled.

Each request to /api/work burns a fixed amount of CPU (WORK_MS) and returns
a payload of `kb` kilobytes, so load on the pods follows the replayed trace.
/api/missing returns 404 so failed requests from the trace can be replayed too.

STARTUP_DELAY emulates a slow-starting service (loading a model, warming a
cache, JVM start...). The readiness probe fails until it has passed, which is
what makes reacting late expensive.
"""

import os
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import Counter, Histogram, make_asgi_app

WORK_MS = float(os.getenv("WORK_MS", "60"))
STARTUP_DELAY = float(os.getenv("STARTUP_DELAY", "20"))
MAX_KB = 256

RECEIVED = Counter("app_received_total", "Requests entering the application")
REQUESTS = Counter("app_requests_total", "Handled requests", ["path", "status"])
BYTES = Counter("app_response_bytes_total", "Bytes sent in response bodies")
LATENCY = Histogram(
    "app_request_duration_seconds",
    "Time spent inside the handler",
    buckets=(0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5),
)

app = FastAPI(title="kubecast demo app")
app.mount("/metrics", make_asgi_app())
_started = time.monotonic()


def burn_cpu(ms: float) -> None:
    # thread_time only advances while this thread is on a CPU, so the work
    # stays the same even when the container is being throttled
    end = time.thread_time() + ms / 1000.0
    x = 0
    while time.thread_time() < end:
        x += 1


@app.middleware("http")
async def record(request: Request, call_next):
    path = request.url.path
    if path.startswith("/metrics") or path == "/healthz":
        return await call_next(request)
    RECEIVED.inc()
    start = time.perf_counter()
    response = await call_next(request)
    LATENCY.observe(time.perf_counter() - start)
    REQUESTS.labels(path=path if path.startswith("/api/") else "other", status=str(response.status_code)).inc()
    return response


@app.get("/healthz")
def healthz():
    if time.monotonic() - _started < STARTUP_DELAY:
        return Response("warming up", status_code=503)
    return {"ok": True}


@app.get("/api/work")
def work(kb: int = 1):
    burn_cpu(WORK_MS)
    body = b"x" * (min(max(kb, 0), MAX_KB) * 1024)
    BYTES.inc(len(body))
    return Response(body, media_type="application/octet-stream")


@app.get("/api/missing")
def missing():
    return Response("not found", status_code=404)
