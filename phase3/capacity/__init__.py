import os
import psutil
import time
import json
import asyncio
import subprocess
import sys
import httpx
import pandas as pd
import numpy as np
from phase3.datasets import OUT, ROOT

CONFIG = json.loads((ROOT / "configs/workloads/local.json").read_text())


def estimate(df):
    passed = (df.p95_ms <= CONFIG["p95_ms"]) & (
        df.success_fraction >= CONFIG["minimum_success"]
    )
    return (
        df[passed]
        .groupby(["service", "workers"])
        .rps.max()
        .rename("highest_passing_rps")
        .reset_index()
    )


def guard(current, recommended, db_ms, previous_capacity, observed_saturated_rate=None):
    if db_ms is None or not np.isfinite(db_ms):
        return current, previous_capacity, "missing"
    if db_ms >= 0.8 * CONFIG["p95_ms"]:
        return current, previous_capacity, "database pressure"
    cap = previous_capacity
    if observed_saturated_rate is not None and observed_saturated_rate > 0:
        cap = 0.9 * cap + 0.1 * observed_saturated_rate
    return max(1, min(20, recommended)), cap, "normal"


async def load(client, urls, kind, rps):
    duration = CONFIG["duration"]
    start = time.perf_counter()

    slots = asyncio.Semaphore(16)
    dispatched = 0

    async def send(i):
        nonlocal dispatched
        due = start + i / rps
        await asyncio.sleep(max(0, due - time.perf_counter()))
        try:
            async with slots:
                if time.perf_counter() - due > 0.5:
                    return np.nan, np.nan
                dispatched += 1
                res = await client.get(urls[i % len(urls)] + "/work", params={"i": i})
            res.raise_for_status()
            return (time.perf_counter() - due) * 1000, res.json()["operation_ms"]
        except httpx.HTTPError:
            return np.nan, np.nan

    n = rps * duration
    times, op = np.array(await asyncio.gather(*(send(i) for i in range(n)))).T
    elapsed = time.perf_counter() - start
    ok = np.isfinite(times).sum()
    p = np.nanpercentile(times, [50, 95, 99])
    return dict(
        service=kind,
        workers=len(urls),
        rps=rps,
        offered=n,
        dispatched=dispatched,
        client_dropped=n - dispatched,
        completed=ok,
        failed=n - ok,
        success_fraction=ok / n,
        throughput=ok / max(duration, elapsed),
        p50_ms=p[0],
        p95_ms=p[1],
        p99_ms=p[2],
        operation_p95_ms=np.nanpercentile(op, 95),
    )


async def run():
    records = []
    if os.getenv("KC_SWEEP") == "1":
        CONFIG.update(duration=5, rps=[200, 400, 650, 900])
    startup = []
    for kind in os.environ.get("KC_SERVICES", "compute").split():
        processes = []
        urls = []
        try:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                for workers in CONFIG["workers"]:
                    port = 18700 + workers
                    url = f"http://127.0.0.1:{port}"
                    began = time.perf_counter()
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "uvicorn",
                            "phase3.benchmarks.service:app",
                            "--port",
                            str(port),
                            "--log-level",
                            "warning",
                        ],
                        env=dict(os.environ, KC_SERVICE=kind),
                    )
                    processes.append(proc)
                    for _ in range(150):
                        if proc.poll() is not None:
                            raise RuntimeError(kind)
                        try:
                            if (await client.get(url + "/healthz")).json()[
                                "kind"
                            ] == kind:
                                break
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(0.1)
                    else:
                        raise TimeoutError(kind)
                    startup.append(
                        dict(
                            service=kind,
                            worker=workers,
                            seconds=time.perf_counter() - began,
                        )
                    )
                    pd.DataFrame(startup).to_csv(OUT / "startup.csv", index=False)
                    urls.append(url)
                    for rate in CONFIG["rps"]:
                        servers = [psutil.Process(p.pid) for p in processes]

                        def cpu():
                            return sum(sum(p.cpu_times()[:2]) for p in servers)

                        before = cpu()
                        record = await load(client, urls, kind, rate)
                        record.update(
                            worker_cpu_s=cpu() - before,
                            worker_end_rss_mb=sum(p.memory_info().rss for p in servers)
                            / 1e6,
                        )
                        records.append(record)
                        df = pd.DataFrame(records)
                        df.to_csv(OUT / "profiles.csv", index=False)
                        estimate(df).to_csv(OUT / "capacity.csv", index=False)
                    print(kind, workers, flush=True)
        finally:
            for proc in processes:
                proc.terminate()
                proc.wait(timeout=15)
