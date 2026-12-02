"""Approach A (Sanket): LightGBM quantile regression.

One booster per quantile level. Every row is (origin t, horizon h); the target is
y[t+h] / level[t], so the same model works across traffic levels.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np

from kubecast.conformal import monotone
from kubecast.features import long_format
from kubecast.interfaces import H, Q_COLS, QUANTILES

warnings.filterwarnings("ignore", message=".*eval_set.*")

DEFAULT_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}


class LGBMQuantile:
    name = "lightgbm"

    def __init__(self, params: dict | None = None, horizon: int = H):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.H = horizon
        self.boosters: dict[float, lgb.Booster] = {}
        self.features: list[str] = []
        self.train_seconds = 0.0

    @staticmethod
    def _origins(lo, hi, H):
        return np.arange(max(lo, 60), hi - H)

    def fit(self, y, ts, train_rng, val_rng=None, verbose=False):
        t0 = time.time()
        X, tgt, *_ = long_format(y, ts, self._origins(*train_rng, self.H), self.H)
        ok = ~np.isnan(tgt)
        X, tgt = X[ok], tgt[ok]
        self.features = list(X.columns)
        eval_set = None
        if val_rng is not None:
            Xv, tv, *_ = long_format(y, ts, self._origins(*val_rng, self.H), self.H)
            okv = ~np.isnan(tv)
            eval_set = [(Xv[okv], tv[okv])]
        for tau in QUANTILES:
            m = lgb.LGBMRegressor(objective="quantile", alpha=tau, **self.params)
            cb = [lgb.early_stopping(50, verbose=False)] if eval_set else None
            m.fit(X, tgt, eval_set=eval_set, eval_metric="quantile", callbacks=cb)
            self.boosters[tau] = m.booster_
            if verbose:
                print(f"tau={tau}: {m.booster_.current_iteration()} trees")
        self.train_seconds = time.time() - t0
        return self

    def predict_batch(self, y, ts, origins) -> np.ndarray:
        origins = np.asarray(origins)
        X, _, lev, *_ = long_format(y, ts, origins, self.H)
        X = X[self.features]
        N = len(origins)
        Q = np.stack([self.boosters[tau].predict(X) * lev for tau in QUANTILES], axis=-1)   # (H*N, K)
        Q = Q.reshape(self.H, N, len(QUANTILES)).transpose(1, 0, 2)
        return monotone(Q)

    def infer_ms(self, y, ts, t) -> float:
        """Time for one live decision: only the last day of history is passed in, as in the cluster."""
        lo = max(0, t - 1500)
        yy, tt, o = y[lo : t + 1], ts[lo : t + 1], np.array([t - lo])
        self.predict_batch(yy, tt, o)
        t0 = time.perf_counter()
        for _ in range(20):
            self.predict_batch(yy, tt, o)
        return (time.perf_counter() - t0) / 20 * 1000

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for tau, b in self.boosters.items():
            b.save_model(str(out / f"booster_{Q_COLS[QUANTILES.index(tau)]}.txt"))
        (out / "meta.json").write_text(json.dumps({"features": self.features, "params": self.params,
                                                   "horizon": self.H, "quantiles": QUANTILES}, indent=2))

    @classmethod
    def load(cls, in_dir):
        d = Path(in_dir)
        meta = json.loads((d / "meta.json").read_text())
        m = cls(meta["params"], meta["horizon"])
        m.features = meta["features"]
        for tau, col in zip(QUANTILES, Q_COLS):
            m.boosters[tau] = lgb.Booster(model_file=str(d / f"booster_{col}.txt"))
        return m
