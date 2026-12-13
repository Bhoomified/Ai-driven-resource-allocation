"""Phase 2 LightGBM quantile forecaster.

Changes over Phase 1 (LGBMQuantile):
  * feature set and target transform are parameters (for the ablation)
  * can be trained *globally* on many apps at once (features are scale-free)
  * tuned hyper-parameters (Optuna on validation pinball loss)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from kubecast.conformal import monotone
from kubecast.features_v2 import inverse_target, long_format_v2
from kubecast.interfaces import H, Q_COLS, QUANTILES

warnings.filterwarnings("ignore")

BASE_PARAMS = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
               "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1, "n_jobs": 2}

# found by tune_lightgbm() on the Azure validation days (see results/phase2/lgbm_optuna.csv)
TUNED_PARAMS = dict(BASE_PARAMS)


class LGBMQuantileV2:
    name = "lightgbm_v2"

    def __init__(self, params=None, fset="v2", target="log", horizon=H, quantiles=QUANTILES):
        self.params = {**BASE_PARAMS, **(params or {})}
        self.fset, self.target, self.H, self.quantiles = fset, target, horizon, list(quantiles)
        self.boosters, self.features, self.train_seconds = {}, [], 0.0

    def _rows(self, y, ts, lo, hi):
        o = np.arange(max(lo, 60), hi - self.H)
        X, tgt, *_ = long_format_v2(y, ts, o, self.H, self.fset, self.target)
        ok = ~np.isnan(tgt)
        return X[ok], tgt[ok]

    def fit_many(self, series, early_stop=True):
        """series: list of (y, ts, train_rng, val_rng). One global model over all of them."""
        t0 = time.time()
        Xs, ts_, Xv, tv = [], [], [], []
        for y, ts, tr, va in series:
            X, t = self._rows(y, ts, *tr); Xs.append(X); ts_.append(t)
            if va is not None and early_stop:
                X2, t2 = self._rows(y, ts, *va); Xv.append(X2); tv.append(t2)
        X, tgt = pd.concat(Xs, ignore_index=True), np.concatenate(ts_)
        self.features = list(X.columns)
        ev = [(pd.concat(Xv, ignore_index=True), np.concatenate(tv))] if Xv else None
        for tau in self.quantiles:
            m = lgb.LGBMRegressor(objective="quantile", alpha=tau, **self.params)
            cb = [lgb.early_stopping(50, verbose=False)] if ev else None
            m.fit(X, tgt, eval_set=ev, eval_metric="quantile", callbacks=cb)
            self.boosters[tau] = m.booster_
        self.train_seconds = time.time() - t0
        return self

    def fit(self, y, ts, train_rng, val_rng=None, verbose=False):
        return self.fit_many([(y, ts, train_rng, val_rng)])

    def predict_batch(self, y, ts, origins):
        origins = np.asarray(origins)
        # features look back at most ~3 days, so only that slice is needed (much faster for short batches)
        lo = max(0, int(origins.min()) - 4500)
        hi = min(len(y), int(origins.max()) + self.H + 1)
        y, ts, origins = y[lo:hi], ts[lo:hi], origins - lo
        X, _, lev, *_ = long_format_v2(y, ts, origins, self.H, self.fset, self.target)
        X = X[self.features]
        N = len(origins)
        Q = np.stack([inverse_target(self.boosters[t].predict(X), lev, self.target) for t in self.quantiles], -1)
        return monotone(Q.reshape(self.H, N, len(self.quantiles)).transpose(1, 0, 2))

    def infer_ms(self, y, ts, t):
        lo = max(0, t - 3000)
        yy, tt, o = y[lo:t + 1], ts[lo:t + 1], np.array([t - lo])
        self.predict_batch(yy, tt, o)
        t0 = time.perf_counter()
        for _ in range(10):
            self.predict_batch(yy, tt, o)
        return (time.perf_counter() - t0) / 10 * 1000

    def importance(self, tau=0.5):
        b = self.boosters[tau]
        return pd.Series(b.feature_importance("gain"), index=self.features).sort_values(ascending=False)

    def save(self, out_dir):
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        for tau, b in self.boosters.items():
            b.save_model(str(out / f"booster_{Q_COLS[QUANTILES.index(tau)]}.txt"))
        (out / "meta.json").write_text(json.dumps({"features": self.features, "params": self.params, "fset": self.fset,
                                                   "target": self.target, "horizon": self.H,
                                                   "quantiles": self.quantiles}, indent=2))

    @classmethod
    def load(cls, in_dir):
        d = Path(in_dir); meta = json.loads((d / "meta.json").read_text())
        m = cls(meta["params"], meta["fset"], meta["target"], meta["horizon"], meta["quantiles"])
        m.features = meta["features"]
        for tau in m.quantiles:
            m.boosters[tau] = lgb.Booster(model_file=str(d / f"booster_{Q_COLS[QUANTILES.index(tau)]}.txt"))
        return m
