"""Replay a per-minute traffic trace against the demo app, compressed in time.

One trace minute is played in `--step-seconds` real seconds. Inside a step,
requests are spread at random (uniform arrival times), a share of them hit
/api/missing to reproduce the trace's error ratio, and the payload size
follows the trace's mean response size.

Everything a run produces goes to --out:
  requests.csv   one line per request: step, send time, latency, status
  replicas.csv   deployment replicas every few seconds (needs RBAC)
  run.json       the arguments used

The current trace time is exported as a Prometheus gauge so the controller
can compute time-of-day features on the replayed clock instead of wall time.
"""

import argparse
import asyncio
import csv
import json
import random
import threading
import time
from pathlib import Path

import aiohttp
import pandas as pd
from prometheus_client import Counter, Gauge, start_http_server

VIRTUAL_TIME = Gauge("loadgen_virtual_time_seconds", "Trace timestamp currently being replayed (epoch seconds)")
STEP = Gauge("loadgen_step", "Index of the trace step being replayed")
SENT = Counter("loadgen_requests_sent_total", "Requests sent")
CURRENT = {"step": 0}


def load_trace(path, start=None, steps=None):
    df = pd.read_csv(path)
    if "ts" in df.columns:                      # KubeCast processed format: ts, y (requests per minute)
        df = df.rename(columns={"ts": "minute", "y": "requests"})
        df["errors"], df["bytes"] = 0, df["requests"] * 1024
    df["minute"] = pd.to_datetime(df["minute"])
    if start:
        df = df[df["minute"] >= pd.Timestamp(start)]
    if steps:
        df = df.head(steps)
    if df.empty:
        raise SystemExit("trace slice is empty")
    return df.reset_index(drop=True)


class Recorder:
    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.fh = open(out / "requests.csv", "w", newline="")
        self.w = csv.writer(self.fh)
        self.w.writerow(["step", "sent_s", "latency_ms", "status"])

    def add(self, step, sent, latency_ms, status):
        self.w.writerow([step, f"{sent:.3f}", f"{latency_ms:.1f}", status])

    def close(self):
        self.fh.close()


async def fire(session, url, rec, step, t0, timeout):
    sent = time.monotonic()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            await r.read()
            status = r.status
    except asyncio.TimeoutError:
        status = 0
    except aiohttp.ClientError:
        status = -1
    rec.add(step, sent - t0, (time.monotonic() - sent) * 1000, status)


async def play_step(session, base, row, step, step_s, scale, rec, t0, timeout, rng):
    n = int(round(row.requests * scale))
    if n == 0:
        return
    err_share = row.errors / row.requests if row.requests else 0.0
    kb = max(0, int(round(row.bytes / max(row.requests, 1) / 1024)))
    begin = time.monotonic()
    tasks = []
    for offset in sorted(rng.uniform(0, step_s) for _ in range(n)):
        delay = begin + offset - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        url = f"{base}/api/missing" if rng.random() < err_share else f"{base}/api/work?kb={kb}"
        SENT.inc()
        tasks.append(asyncio.create_task(fire(session, url, rec, step, t0, timeout)))
    await asyncio.gather(*tasks)


def watch_replicas(out: Path, namespace: str, deployment: str, t0: float, stop: threading.Event, every=3.0):
    try:
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        api = client.AppsV1Api()
    except Exception as exc:  # running without cluster access is fine
        print(f"replica watcher disabled: {exc}")
        return
    with open(out / "replicas.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "step", "spec", "ready"])
        while not stop.is_set():
            try:
                d = api.read_namespaced_deployment(deployment, namespace)
                w.writerow([f"{time.monotonic() - t0:.1f}", CURRENT["step"],
                            d.spec.replicas, d.status.ready_replicas or 0])
                fh.flush()
            except Exception as exc:
                print(f"replica watcher: {exc}")
            stop.wait(every)


async def replay(args):
    trace = load_trace(args.trace, args.start, args.steps)
    out = Path(args.out)
    rec = Recorder(out)
    (out / "run.json").write_text(json.dumps(vars(args), indent=2))
    rng = random.Random(args.seed)
    t0 = time.monotonic()
    stop = threading.Event()
    watcher = threading.Thread(target=watch_replicas, args=(out, args.namespace, args.deployment, t0, stop), daemon=True)
    watcher.start()

    conn = aiohttp.TCPConnector(limit=args.max_connections)
    async with aiohttp.ClientSession(connector=conn) as session:
        running = []
        for i, row in enumerate(trace.itertuples(index=False)):
            step_start = t0 + i * args.step_seconds
            delay = step_start - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            VIRTUAL_TIME.set(pd.Timestamp(row.minute).timestamp())
            STEP.set(i)
            CURRENT["step"] = i
            running.append(asyncio.create_task(
                play_step(session, args.url, row, i, args.step_seconds, args.scale, rec, t0, args.timeout, rng)))
            running = [t for t in running if not t.done()]
            if i % 20 == 0:
                print(f"step {i}/{len(trace)}  {row.minute}  requests={int(row.requests * args.scale)}", flush=True)
        await asyncio.gather(*running)
    stop.set()
    rec.close()
    print(f"done, results in {out}")


async def profile(args):
    """Constant-rate test against a single replica to find its capacity."""
    rates = [float(r) for r in args.rates.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=args.max_connections)) as session:
        for rate in rates:
            lat, codes = [], []

            async def one():
                s = time.monotonic()
                try:
                    async with session.get(f"{args.url}/api/work?kb=16", timeout=aiohttp.ClientTimeout(total=args.timeout)) as r:
                        await r.read()
                        codes.append(r.status)
                except Exception:
                    codes.append(0)
                lat.append((time.monotonic() - s) * 1000)

            tasks, end = [], time.monotonic() + args.profile_seconds
            while time.monotonic() < end:
                tasks.append(asyncio.create_task(one()))
                await asyncio.sleep(rng.expovariate(rate))
            await asyncio.gather(*tasks)
            s = pd.Series(lat)
            ok = sum(c == 200 for c in codes) / max(len(codes), 1)
            rows.append({"rps": rate, "p50_ms": s.quantile(.5), "p95_ms": s.quantile(.95), "ok_ratio": ok})
            print(f"{rate:6.1f} rps  p50 {s.quantile(.5):7.1f} ms  p95 {s.quantile(.95):7.1f} ms  ok {ok:.3f}", flush=True)
            await asyncio.sleep(5)
    df = pd.DataFrame(rows)
    df.to_csv(out / "profile.csv", index=False)
    good = df[(df["p95_ms"] <= args.slo_ms) & (df["ok_ratio"] > 0.99)]
    if good.empty:
        print("no tested rate met the SLO; try lower rates")
    else:
        best = good["rps"].max()
        print(f"\none pod sustains ~{best} rps within a p95 of {args.slo_ms} ms")
        print(f"-> capacityPerPod for stepSeconds={args.step_seconds}: {best * args.step_seconds:.0f} requests/step")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "profile"], default="replay")
    ap.add_argument("--trace", default="/trace/trace.csv")
    ap.add_argument("--start", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--step-seconds", type=float, default=15)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--url", default="http://kubecast-app.kubecast-demo.svc:8080")
    ap.add_argument("--out", default="/results/run")
    ap.add_argument("--namespace", default="kubecast-demo")
    ap.add_argument("--deployment", default="kubecast-app")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--max-connections", type=int, default=400)
    ap.add_argument("--metrics-port", type=int, default=9100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hold", action="store_true", help="sleep after finishing so results can be copied out")
    ap.add_argument("--rates", default="2,4,6,8,10,12,14")
    ap.add_argument("--profile-seconds", type=float, default=60)
    ap.add_argument("--slo-ms", type=float, default=300)
    args = ap.parse_args()

    start_http_server(args.metrics_port)
    asyncio.run(replay(args) if args.mode == "replay" else profile(args))
    if args.hold:
        print("holding, copy the results with kubectl cp")
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
