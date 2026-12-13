"""E6-E10: the full system on real Azure data.

  1. final forecaster: global LightGBM v2 (tuned params) trained on the 5 apps + 20 extra apps
  2. calibration methods on the final model: raw / split conformal / ACI
  3. RQ1 on real data: static vs ACI vs retrain vs ACI+retrain (natural drift + injected x2 jump)
  4. Q-learning tuning on validation days, then
  5. policy comparison on the test days: HPA, fixed-tau, newsvendor, BACC-lite, Q-learning, oracle
  6. exports for the dashboard (embed json) and the leaderboard
"""
import json, sys, time, itertools
from common import *
from lgbm_v2 import LGBMQuantileV2
from rq1 import VARIANTS, stream, rolling_coverage, recovery_minutes
from qlearn import QAgent
from kubecast.io import inject_level_shift
from kubecast.sim import ClusterEnv, run_policy, summarize
from kubecast.experiments import forecasts_dict, run_grid
from kubecast.policies.rules import HPA, Newsvendor, BACCLite, Oracle
from kubecast.drift import PageHinkley
from kubecast.stats import paired_compare

STEPS = sys.argv[1:] or ["model", "calib", "rq1", "qtune", "policies", "export"]
MODEL_DIR = OUT / "models" / "lightgbm_v2_global"
bp = OUT / "best_params.json"
PARAMS = json.loads(bp.read_text()) if bp.exists() else {}
data = {n: get(n) for n in APPS}

# ------------------------------------------------------------------ 1. final model
if "model" in STEPS:
    series = [(get(n)[0], get(n)[1], get(n)[2]["train"], get(n)[2]["val"]) for n in APPS]
    m = LGBMQuantileV2(PARAMS, fset="v2", target="log").fit_many(series)
    m.save(MODEL_DIR)
    m.importance(0.5).to_csv(OUT / "final_importance_q50.csv")
    print("final model trained in", round(m.train_seconds), "s", flush=True)
model = LGBMQuantileV2.load(MODEL_DIR)

# forecasts for validation + test origins, cached
FC = {}
for n, (y, ts, sp) in data.items():
    p = OUT / "fc" / f"final_{n}.npz"
    if p.exists() and "model" not in STEPS:
        z = np.load(p); FC[n] = (z["vo"], z["Qv"], z["to"], z["Qt"])
    else:
        vo, to = origins(sp["val"]), origins(sp["test"])
        FC[n] = (vo, model.predict_batch(y, ts, vo), to, model.predict_batch(y, ts, to))
        (OUT / "fc").mkdir(exist_ok=True); np.savez_compressed(p, vo=vo, Qv=FC[n][1], to=to, Qt=FC[n][3])

# ------------------------------------------------------------------ 2. calibration
if "calib" in STEPS:
    rows = []
    for n, (y, ts, sp) in data.items():
        vo, Qv, to, Qt = FC[n]; Yv, Yt = actuals(y, vo, H), actuals(y, to, H)
        rows.append({"model": "final", "trace": n, "calib": "raw", **scores(Yt, Qt)})
        rows.append({"model": "final", "trace": n, "calib": "split", **scores(Yt, OneSidedConformal().fit(Qv, Yv).apply(Qt))})
        for g in (0.002, 0.005, 0.02):
            Qa = aci_stream(y, to, Qt, gamma=g, window=1440, init_scores=Yv[..., None] - Qv)
            rows.append({"model": "final", "trace": n, "calib": f"aci_g{g}", **scores(Yt, Qa)})
        rows[-1]["infer_ms"] = model.infer_ms(y, ts, sp["test"][0] + 100)
        print("calib", n, flush=True)
    save(pd.DataFrame(rows), "final_calibration.csv")

# ------------------------------------------------------------------ 3. RQ1 on real data
if "rq1" in STEPS:
    def factory(params, horizon):
        return LGBMQuantileV2(params, fset="v2", target="log", horizon=horizon)
    sc = CFG["scenarios"]["level_shift"]; out = []
    curves = {}
    for n, (y0, ts, sp) in data.items():
        vo, Qv, _, _ = FC[n]; Yv = actuals(y0, vo, H)
        shift_at = sp["test"][0] + int((sp["test"][1] - sp["test"][0]) * sc["at_fraction"])
        for scen, y in (("natural", y0), ("jump_x2", inject_level_shift(y0, shift_at, sc["factor"]))):
            for v in VARIANTS:
                t0 = time.time()
                o, Q, ev = stream(factory, model, y, ts, sp["test"], Qv, Yv, CFG, v)
                cov = rolling_coverage(y, o, Q); post = o >= shift_at
                s = scores(actuals(y, o, H), Q)
                out.append({"trace": n, "scenario": scen, "variant": v, **s,
                            "coverage_after": float(np.nanmean(cov[post])),
                            "recovery_min": recovery_minutes(cov, int(np.argmax(post))) if scen == "jump_x2" else np.nan,
                            "retrains": sum(e["event"] == "retrained" for e in ev), "seconds": time.time() - t0})
                curves[f"{n}|{scen}|{v}"] = cov[::5].round(3).tolist()
            print("rq1", n, scen, flush=True)
            save(pd.DataFrame(out), "rq1_real.csv")
    (OUT / "rq1_curves.json").write_text(json.dumps(curves))

# ------------------------------------------------------------------ calibrated forecast stream for the simulator
def aci_fc(n):
    """ACI-calibrated forecasts over validation + test, streamed online (what the brain sees live)."""
    y, ts, sp = data[n]; vo, Qv, to, Qt = FC[n]
    o = np.concatenate([vo, np.arange(vo[-1] + 1, to[0]), to])
    Qmid = model.predict_batch(y, ts, np.arange(vo[-1] + 1, to[0])) if to[0] > vo[-1] + 1 else np.zeros((0, H, 6))
    Q = np.concatenate([Qv, Qmid, Qt])
    tr = np.arange(sp["val"][0] - 1440, sp["val"][0] - H)            # last training day seeds the scores
    Qtr = model.predict_batch(y, ts, tr)
    Qc = aci_stream(y, o, Q, gamma=0.005, window=1440, init_scores=actuals(y, tr, H)[..., None] - Qtr)
    return o, Qc

if any(s in STEPS for s in ("qtune", "policies", "export")):
    CAL = {}
    for n in APPS:
        p = OUT / "fc" / f"aci_{n}.npz"
        if p.exists():
            z = np.load(p); CAL[n] = (z["o"], z["Q"])
        else:
            CAL[n] = aci_fc(n); np.savez_compressed(p, o=CAL[n][0], Q=CAL[n][1])
    print("calibrated streams ready", flush=True)

def mu_of(n):
    y, ts, sp = data[n]
    return ClusterEnv.mu_for_trace(y[sp["test"][0]:sp["test"][1]], CFG["sim"]["target_peak_pods"])

# ------------------------------------------------------------------ 4. Q-learning tuning (validation days, r = 9)
if "qtune" in STEPS:
    grid = list(itertools.product([0.05, 0.1, 0.2], [0.0, 0.5, 2.0], [150, 400]))
    res = []
    for alpha, cc, ep in grid:
        tot, base = 0.0, 0.0
        for n in APPS:
            y, ts, sp = data[n]; fc = forecasts_dict(*CAL[n]); mu = mu_of(n)
            ag = QAgent(9.0, alpha=alpha, change_cost=cc, seed=1)
            day10 = sp["val"][0]
            wins = [(s, s + 720) for s in range(day10, day10 + 1440 - 720, 120)]          # train on day 10
            ag.train(lambda sd: ClusterEnv(y, CFG, mu, 9.0, fc, sd), wins, episodes=ep // len(APPS), eps_start=0.3, verbose=False)
            a, b = day10 + 1440, sp["val"][1] - 11                                          # select on day 11
            for seed in (0, 1):
                tot += summarize(run_policy(ClusterEnv(y, CFG, mu, 9.0, fc, seed), ag, a, b))["total_cost"]
                base += summarize(run_policy(ClusterEnv(y, CFG, mu, 9.0, fc, seed), Newsvendor(9.0), a, b))["total_cost"]
        res.append({"alpha": alpha, "change_cost": cc, "episodes": ep, "val_cost": tot, "newsvendor_val_cost": base,
                    "rel_to_newsvendor": tot / base - 1})
        print("qtune", alpha, cc, ep, round(tot / base - 1, 4), flush=True)
    df = pd.DataFrame(res).sort_values("val_cost"); save(df, "qlearning_tuning.csv")
    (OUT / "q_best.json").write_text(json.dumps(df.iloc[0][["alpha", "change_cost", "episodes"]].to_dict()))

# ------------------------------------------------------------------ 5. policies on the test days
if "policies" in STEPS:
    qb = json.loads((OUT / "q_best.json").read_text()) if (OUT / "q_best.json").exists() else {"alpha": 0.1, "change_cost": 0.5, "episodes": 300}
    rows = []
    for n in APPS:
        y, ts, sp = data[n]; o, Qc = CAL[n]; fc = forecasts_dict(o, Qc); mu = mu_of(n)
        agents = {}
        for r in CFG["sim"]["cost_ratios"]:
            ag = QAgent(r, alpha=qb["alpha"], change_cost=qb["change_cost"], seed=1)
            wins = [(s, s + 720) for s in range(sp["val"][0], sp["val"][1] - 740, 120)]
            ag.train(lambda sd: ClusterEnv(y, CFG, mu, r, fc, sd), wins, episodes=int(qb["episodes"]), eps_start=0.3, verbose=False)
            agents[r] = ag
        fac = {"hpa": lambda r, s: HPA(), "fixed_tau90": lambda r, s: Newsvendor(9.0), "newsvendor": lambda r, s: Newsvendor(r),
               "bacc_lite": lambda r, s, y=y: BACCLite(y), "qlearning": lambda r, s, A=agents: A[r],
               "qlearning_untrained": lambda r, s: QAgent(r), "oracle": lambda r, s, y=y: Oracle(y)}
        rows.append(run_grid(y, sp["test"], fc, fac, CFG, n, "lightgbm_v2_aci"))
        print("policies", n, flush=True)
        save(pd.concat(rows), "policies_real.csv")
    g = pd.concat(rows)
    st = [paired_compare(g, m, a, b) for a, b in [("newsvendor", "hpa"), ("newsvendor", "fixed_tau90"), ("qlearning", "newsvendor"),
                                                   ("newsvendor", "bacc_lite"), ("qlearning", "qlearning_untrained")]
          for m in ("total_cost", "slo_violation_pct", "avg_pods")]
    save(pd.DataFrame(st), "policies_stats.csv")

# ------------------------------------------------------------------ 6. dashboard export
if "export" in STEPS:
    traces = {}
    labels = {"azure_app1": "diurnal web app", "azure_app4": "level shift", "azure_app3": "bursty", "azure_app2": "on/off cycles"}
    for n in ["azure_app1", "azure_app4", "azure_app3", "azure_app2"]:
        y, ts, sp = data[n]; o, Qc = CAL[n]; fc = forecasts_dict(o, Qc); mu = mu_of(n)
        a, b = sp["test"][0], sp["test"][0] + 2 * 1440
        pos = {int(t): i for i, t in enumerate(o)}
        idx = [pos[t] for t in range(a, b)]
        Qs = Qc[idx]
        pol = {}
        for r in (3, 9, 19):
            df = run_policy(ClusterEnv(y, CFG, mu, r, fc, 0), Newsvendor(r), a - 1, b)
            pol[str(r)] = {"ready": df["ready"].astype(int).tolist(), "billed": df["billed"].astype(int).tolist(),
                           "slow": (1000 * df["slow"] / df["y"].clip(lower=1)).round().astype(int).tolist()}
        dh = run_policy(ClusterEnv(y, CFG, mu, 9, fc, 0), HPA(), a - 1, b)
        ph, drift = PageHinkley(CFG["drift"]["ph_delta"], CFG["drift"]["ph_lambda"]), []
        for i, t in enumerate(range(a, b)):
            if ph.update(abs(np.log1p(y[t]) - np.log1p(fc[t - 1][0, 1]))):
                drift.append(i); ph.reset()
        traces[n] = {"label": labels[n], "ts0": int(pd.Timestamp(ts[a]).timestamp() * 1000), "mu": round(mu, 2),
                     "y": y[a:b].round().astype(int).tolist(),
                     "fan": {k: Qs[:, :, j].round().astype(int).tolist() for k, j in (("q10", 0), ("q50", 1), ("q90", 3), ("q98", 5))},
                     "policies": pol,
                     "hpa": {"ready": dh["ready"].astype(int).tolist(), "billed": dh["billed"].astype(int).tolist(),
                             "slow": (1000 * dh["slow"] / dh["y"].clip(lower=1)).round().astype(int).tolist()},
                     "drift": drift}
    lb = json.loads((OUT / "leaderboard.json").read_text()) if (OUT / "leaderboard.json").exists() else []
    emb = {"generated": time.strftime("%Y-%m-%d"), "traces": traces, "leaderboard": lb}
    (OUT / "dashboard_embed.json").write_text(json.dumps(emb, separators=(",", ":")))
    print("export done", (OUT / "dashboard_embed.json").stat().st_size // 1024, "KB")
