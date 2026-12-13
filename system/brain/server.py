"""KubeCast Brain HTTP service + dashboard.

Two modes (env MODE):
  live    the operator POSTs one observation per control step to /api/observe and applies the answer
  replay  no cluster needed: the brain replays a real Azure trace through the cluster simulator and
          runs Kubernetes' HPA side by side, so the dashboard shows both (default; used for the demo)

Run:  uvicorn server:app --port 8000      then open http://localhost:8000
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import Gauge, make_asgi_app
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine import ROOT, Brain, load_forecaster  # noqa: E402

from kubecast.config import load_config  # noqa: E402
from kubecast.io import load_trace, splits  # noqa: E402
from kubecast.policies.rules import HPA  # noqa: E402
from kubecast.sim import ClusterEnv  # noqa: E402

MODE = os.getenv("MODE", "replay")
MODEL_DIR = os.getenv("MODEL_DIR", str(ROOT / "results" / "phase2" / "models" / "lightgbm_v2_global"))
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data" / "processed")))
DASH = Path(os.getenv("DASHBOARD", str(ROOT / "system" / "dashboard" / "index.html")))
CFG = load_config()

G_REQ = Gauge("kubecast_requests", "Requests in the last step")
G_DES = Gauge("kubecast_desired_replicas", "Replicas the brain asks for")
G_Q90 = Gauge("kubecast_forecast_q90_peak", "Peak of the calibrated q90 forecast over the horizon")

app = FastAPI(title="KubeCast Brain")
app.mount("/metrics", make_asgi_app())
forecaster, model_name = load_forecaster(MODEL_DIR)


class Observation(BaseModel):
    ts: str
    requests: float
    current_pods: int | None = None


class Settings(BaseModel):
    cost_ratio: float | None = None
    speed: float | None = None
    trace: str | None = None
    paused: bool | None = None


# ----------------------------------------------------------------------------- live mode
def retrain_fn(y, ts):
    """Background retrain on the recent history (only used if it beats the current model on a holdout)."""
    if model_name != "lightgbm_v2":
        return None
    from lgbm_v2 import LGBMQuantileV2
    cut = int(len(y) * 0.8)
    return LGBMQuantileV2({**forecaster.params, "n_estimators": 600}, forecaster.fset, forecaster.target).fit(y, ts, (60, cut), (cut, len(y)))


live_brain = Brain(retrain_fn=retrain_fn, forecaster=forecaster, capacity_per_pod=float(os.getenv("CAPACITY_PER_POD", "60")),
                   cost_ratio=float(os.getenv("COST_RATIO", "9")), startup_minutes=int(os.getenv("STARTUP_MINUTES", "2")),
                   min_pods=int(os.getenv("MIN_PODS", "1")), max_pods=int(os.getenv("MAX_PODS", "10")))


@app.post("/api/observe")
def observe(o: Observation):
    out = live_brain.step(o.ts, o.requests, o.current_pods)
    G_REQ.set(o.requests); G_DES.set(out["desired"])
    if out["forecast"]:
        G_Q90.set(max(out["forecast"]["q90"]))
    return out


# ----------------------------------------------------------------------------- replay mode
class Replay:
    """Replays the test days of a trace: KubeCast brain vs HPA, each in its own simulated cluster."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frames = deque(maxlen=6000)
        self.speed, self.paused, self.cost_ratio = float(os.getenv("SPEED", "8")), False, 9.0
        self.trace = os.getenv("TRACE", "azure_app1")
        self.subscribers: list[asyncio.Queue] = []
        self.loop = None
        self.restart = True

    def setup(self):
        y, ts = load_trace(self.trace, DATA_DIR)
        sp = splits(self.trace, ts, CFG)
        self.y, self.ts = y, ts
        start = sp["test"][0] - 1
        mu = ClusterEnv.mu_for_trace(y[sp["test"][0]:sp["test"][1]], CFG["sim"]["target_peak_pods"])
        self.env_k = ClusterEnv(y, CFG, mu, self.cost_ratio, None, seed=0)
        self.env_h = ClusterEnv(y, CFG, mu, self.cost_ratio, None, seed=0)
        # seed the online calibrator with the errors of the last day before the replay starts
        seed_o = np.arange(start - 1440, start - 10)
        Qs = forecaster.predict_batch(y, ts, seed_o)
        Ys = y[seed_o[:, None] + np.arange(1, 11)[None, :]]
        self.brain = Brain(forecaster, mu, self.cost_ratio, CFG["sim"]["startup_minutes"], CFG["sim"]["min_pods"],
                           CFG["sim"]["max_pods"], name=self.trace, init_scores=Ys[..., None] - Qs)
        for t in range(max(0, start - 3 * 1440), start):          # warm the brain's history (no decisions)
            self.brain.y.append(float(y[t])); self.brain.ts.append(ts[t])
        self.obs_k, self.obs_h = self.env_k.reset(start), self.env_h.reset(start)
        self.hpa = HPA(); self.hpa.reset()
        self.stop_at = sp["test"][1] - 2
        self.tot = {"k_cost": 0.0, "h_cost": 0.0, "k_viol": 0, "h_viol": 0, "k_pm": 0, "h_pm": 0, "n": 0}
        self.frames.clear()
        self.restart = False

    def tick(self):
        t = self.obs_k["t"]
        out = self.brain.step(self.ts[t], self.y[t], self.obs_k["target"])
        self.obs_k, ck, ik = self.env_k.step(out["desired"])
        self.obs_h, ch, ih = self.env_h.step(self.hpa.decide(self.obs_h))
        T = self.tot
        T["k_cost"] += ck; T["h_cost"] += ch; T["k_viol"] += ik["violation"]; T["h_viol"] += ih["violation"]
        T["k_pm"] += ik["billed"]; T["h_pm"] += ih["billed"]; T["n"] += 1
        fc = out["forecast"] or {}
        frame = {
            "t": int(ik["t"]), "ts": str(self.ts[ik["t"]]), "y": ik["y"],
            "q10": fc.get("q10", [None])[0], "q50": fc.get("q50", [None])[0], "q90": fc.get("q90", [None])[0],
            "q98": fc.get("q98", [None])[0], "fan": fc,
            "k_ready": ik["ready"], "k_billed": ik["billed"], "k_slow": ik["slow"] / max(ik["y"], 1), "k_viol": ik["violation"],
            "h_ready": ih["ready"], "h_billed": ih["billed"], "h_slow": ih["slow"] / max(ih["y"], 1), "h_viol": ih["violation"],
            "mu": self.env_k.mu_safe, "tau": out["tau"], "aci": out["aci_level_q90"],
            "totals": {k: (float(v) if not isinstance(v, int) else v) for k, v in T.items()},
            "events": [e for e in list(self.brain.events)[-5:]],
        }
        self.brain.events.clear()
        with self.lock:
            self.frames.append(frame)
        return frame

    def run(self):
        while True:
            if self.restart:
                self.setup()
            if self.paused or self.obs_k["t"] >= self.stop_at:
                time.sleep(0.2)
                if self.obs_k["t"] >= self.stop_at and not self.paused:
                    self.restart = True                # loop the demo
                continue
            t0 = time.time()
            f = self.tick()
            if self.loop:
                for q in list(self.subscribers):
                    self.loop.call_soon_threadsafe(q.put_nowait, f)
            time.sleep(max(0.0, 1.0 / self.speed - (time.time() - t0)))


replay = Replay()


@app.on_event("startup")
async def _start():
    replay.loop = asyncio.get_running_loop()
    if MODE == "replay":
        threading.Thread(target=replay.run, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(DASH)


@app.get("/healthz")
def healthz():
    return {"ok": True, "mode": MODE, "model": model_name}


@app.get("/api/history")
def history(n: int = 720):
    with replay.lock:
        return list(replay.frames)[-n:]


@app.get("/api/info")
def info():
    lb = ROOT / "results" / "phase2" / "leaderboard.json"
    return {"mode": MODE, "model": model_name, "trace": replay.trace, "speed": replay.speed, "cost_ratio": replay.cost_ratio,
            "traces": sorted(p.stem for p in DATA_DIR.glob("azure_app*.csv")),
            "leaderboard": json.loads(lb.read_text()) if lb.exists() else None}


@app.post("/api/settings")
def settings(s: Settings):
    if s.speed:
        replay.speed = float(min(max(s.speed, 0.5), 120))
    if s.paused is not None:
        replay.paused = s.paused
    if s.cost_ratio:
        replay.cost_ratio = float(s.cost_ratio)
        if hasattr(replay, "brain"):
            replay.brain.set_cost_ratio(s.cost_ratio)
            replay.env_k.c_u = replay.env_h.c_u = s.cost_ratio / replay.env_k.mu_safe
    if s.trace and s.trace != replay.trace:
        replay.trace, replay.restart = s.trace, True
    return info()


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    replay.subscribers.append(q)
    try:
        while True:
            await sock.send_text(json.dumps(await q.get(), default=float))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        replay.subscribers.remove(q)
