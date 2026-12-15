"""Direct, locally normalized regression. Only mature labels may be scored."""

import os
import time
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from phase3.datasets import OUT, ROOT
from phase3.study import LEVELS, NAMES, TRAIN, TEST, END, score
import json
import optuna
import resource

PROFILE = os.getenv("KC_PROFILE", "standard")
TRIALS, EPOCHS, STRIDE = json.loads(
    (ROOT / "configs/models/profiles.json").read_text()
)[PROFILE]
H = [1, 5, 10, 15, 30]
CURVES = []
TRIALLOG = []
optuna.logging.set_verbosity(optuna.logging.WARNING)


def series(key):
    return pd.read_parquet(OUT / "inputs" / f"{key}.parquet").target_value.to_numpy()


def sample(y, h, start, end, stride=1):
    t = np.arange(max(1440, start), end - h, stride)
    w = y[t[:, None] + np.arange(-29, 1)]
    scale = np.maximum(1, w.mean(1))
    z = np.column_stack((w, y[t - 1440 + h], w.std(1))) / scale[:, None]
    return z, y[t + h] / scale, scale, t


class Model:
    def __init__(self, name, params):
        self.name = name
        self.params = params
        self.offset = np.zeros(6)

    def fit(self, x, y, v, a):
        p = self.params
        if self.name == "MLP":
            torch.manual_seed(42)
            width = p["width"]
            self.net = nn.Sequential(
                nn.Linear(x.shape[1], width),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(width, 1),
            )
            opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"])
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2)
            best = float("inf")
            stale = 0
            tx, ty = torch.Tensor(x), torch.Tensor(y)
            self.curve = []
            for epoch in range(EPOCHS):
                self.net.train()
                for ids in torch.randperm(len(y)).split(256):
                    loss = nn.functional.l1_loss(self.net(tx[ids]).flatten(), ty[ids])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    opt.step()
                error = abs(self.predict(v) - a).mean()
                self.curve.append(error)
                sched.step(error)
                if error < best:
                    best = error
                    weights = {
                        k: v.detach().clone() for k, v in self.net.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                    if stale >= 4:
                        break
            self.net.load_state_dict(weights)
        elif self.name in ("RF", "LightGBM", "XGBoost", "CatBoost"):
            common = dict(random_state=42, n_jobs=2)
            self.net = {
                "RF": lambda: RandomForestRegressor(
                    n_estimators=40, max_depth=9, **common
                ),
                "LightGBM": lambda: LGBMRegressor(**p, verbosity=-1, **common),
                "XGBoost": lambda: XGBRegressor(**p, **common),
                "CatBoost": lambda: CatBoostRegressor(
                    **p,
                    thread_count=2,
                    random_seed=42,
                    allow_writing_files=False,
                    verbose=False,
                ),
            }[self.name]()
            self.net.fit(x, y)
        self.offset = np.quantile(a - self.predict(v), LEVELS)
        return self

    def predict(self, x):
        if self.name == "Persistence":
            return x[:, 29]
        if self.name == "Yesterday":
            return x[:, 30]
        if self.name == "Mean":
            return x[:, :30].mean(1)
        if self.name == "MLP":
            with torch.no_grad():
                return self.net.eval()(torch.Tensor(x)).flatten().numpy()
        if self.name == "LightGBM":
            return self.net.booster_.predict(x, num_threads=2)
        return self.net.predict(x)

    def predict_quantiles(self, x):
        return np.maximum(0, self.predict(x)[:, None] + self.offset)

    def model_metadata(self):
        return dict(model=self.name, params=self.params, interval="validation residual")

    def save(self, path):
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path):
        # Trusted local checkpoints only.
        return pickle.loads(path.read_bytes())


def train(name, batch, domain, h):
    x, y, v, a = batch

    def objective(trial):
        if name == "MLP":
            p = dict(
                width=trial.suggest_categorical("width", [16, 32, 64]),
                lr=trial.suggest_float("lr", 0.001, 0.02, log=True),
            )
        else:
            p = dict(
                max_depth=trial.suggest_int("max_depth", 3, 7),
                n_estimators=trial.suggest_int("n_estimators", 30, 90),
                learning_rate=trial.suggest_float(
                    "learning_rate", 0.03, 0.18, log=True
                ),
            )
        m = Model(name, p).fit(x, y, v, a)
        for i, err in enumerate(getattr(m, "curve", [])):
            CURVES.append([domain, h, trial.number, i, err])
        return float(abs(m.predict(v) - a).mean())

    params = {}
    if name in ("LightGBM", "XGBoost", "CatBoost", "MLP"):
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=2)
        )
        study.optimize(objective, n_trials=TRIALS, catch=(ValueError,))
        for t in study.trials:
            TRIALLOG.append(
                [domain, h, name, t.number, t.state.name, t.value, json.dumps(t.params)]
            )
        params = study.best_params
    return Model(name, params).fit(x, y, v, a)


def adaptive(actual, paths, h):
    # Soft weights updated once every 30 minutes from 120 settled observations.
    loss = np.abs(paths[:, :, 1] - actual[:, None])
    track = pd.DataFrame(loss).rolling(120, min_periods=1).mean().shift(h).iloc[::30]
    weight = 1 / (1 + track.fillna(0).to_numpy())
    weight /= weight.sum(1, keepdims=True)
    return (paths * np.repeat(weight, 30, axis=0)[: len(paths), :, None]).sum(1)


def execute():
    source = [f"azure_app{i}" for i in range(5)]
    target = "azure2021_all"
    held = [f"azure_extra{i:02}" for i in range(20)]
    models = [
        "Persistence",
        "Yesterday",
        "Mean",
        "RF",
        "LightGBM",
        "XGBoost",
        "CatBoost",
        "MLP",
    ]
    folder = OUT / "checkpoints"
    folder.mkdir()
    rows = []
    for domain, keys in [("2019", source), ("2021", [target])]:
        for h in H:
            print(domain, h, flush=True)

            def batch(begin, end, step):
                data = [sample(series(k), h, begin, end, step) for k in keys]
                return [np.concatenate(v) for v in list(zip(*data))[:2]]

            parts = batch(0, TRAIN, STRIDE) + batch(TRAIN, TEST, STRIDE)
            fitted = {}
            for name in models:
                tic = time.perf_counter()
                m = train(name, parts, domain, h)
                seconds = time.perf_counter() - tic
                path = folder / f"{domain}-{h}-{name}.pkl"
                m.save(path)
                loaded = Model.load(path)
                np.testing.assert_allclose(
                    loaded.predict(parts[2][:10]), m.predict(parts[2][:10])
                )
                fitted[name] = (loaded, seconds, path.stat().st_size)
            tasks = [("within", k) for k in keys]
            if domain == "2019":
                tasks += [("held-out", k) for k in held] + [
                    ("zero-shot", target),
                    ("few-shot", target),
                ]
            for setting, key in tasks:
                y = series(key)
                x, a, scale, t = sample(y, h, TEST, END)
                actual = y[t + h]
                naive = abs(actual - y[t]).mean()
                preds = {}
                costs = {}
                for name, (m, seconds, size) in fitted.items():
                    begin = time.perf_counter()
                    q = m.predict_quantiles(x)
                    if setting == "few-shot":
                        vx, va, _, _ = sample(y, h, TEST - 1440, TEST)
                        adjust = np.quantile(va - m.predict(vx), LEVELS)
                        q = np.maximum(0, m.predict(x)[:, None] + adjust)
                    preds[name] = q * scale[:, None]
                    costs[name] = (
                        seconds,
                        size,
                        1e6 * (time.perf_counter() - begin) / len(x),
                    )
                if setting != "zero-shot":
                    tic = time.perf_counter()
                    preds["Adaptive"] = adaptive(
                        actual, np.stack(list(preds.values()), axis=1), h
                    )
                    costs["Adaptive"] = (
                        0,
                        0,
                        1e6 * (time.perf_counter() - tic) / len(x),
                    )
                output = {"origin": t, "target": t + h, "actual": actual}
                for name, q in preds.items():
                    metrics = score(actual, q)
                    seconds, size, us = costs[name]
                    denom = abs(np.diff(y[:TRAIN])).mean()
                    rows.append(
                        dict(
                            source=domain,
                            setting=setting,
                            workload=key,
                            model=name,
                            horizon=h,
                            relative_mae=metrics["mae"] / max(naive, 1e-9),
                            mase=metrics["mae"] / max(denom, 1e-9),
                            wql=2 * metrics["pinball"] / max(actual.mean(), 1e-9),
                            calibration_gap=metrics["coverage80"] - 0.8,
                            train_s=seconds,
                            model_bytes=size,
                            inference_us=us,
                            peak_process_kib=resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss,
                            **metrics,
                        )
                    )
                    output.update(
                        {name + "_" + col: q[:, idx] for idx, col in enumerate(NAMES)}
                    )
                pd.DataFrame(output).to_parquet(
                    folder / f"{setting}-{key}-{h}.parquet", index=False
                )
            pd.DataFrame(rows).to_csv(OUT / "models.csv", index=False)
            pd.DataFrame(
                TRIALLOG,
                columns=[
                    "domain",
                    "h",
                    "model",
                    "trial",
                    "status",
                    "loss",
                    "parameters",
                ],
            ).to_csv(OUT / "trials.csv", index=False)
            pd.DataFrame(
                CURVES, columns=["domain", "h", "trial", "epoch", "loss"]
            ).to_csv(OUT / "curves.csv", index=False)
