"""Approach B, part 2 (Sneha): Chronos-Bolt as a zero-shot forecaster (no training).

Chronos-Bolt returns the quantiles 0.1, 0.2, ..., 0.9. Our quantile set also has
0.95 and 0.98; for those we start from the 0.9 forecast and let conformal
calibration (split or ACI) add the right offset.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from kubecast.conformal import monotone
from kubecast.interfaces import H, QUANTILES

BOLT_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class ChronosBolt:
    def __init__(self, model_id="amazon/chronos-bolt-small", context=512, device=None, batch=256):
        from chronos import BaseChronosPipeline   # pip install chronos-forecasting
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=self.device, torch_dtype=dtype)
        self.name = model_id.split("/")[-1]
        self.context, self.batch = context, batch

    def _predict(self, contexts):
        # positional first argument: it is called `inputs` in chronos-forecasting 2.x and `context` in 1.x
        if hasattr(self.pipe, "predict_quantiles"):
            q, _ = self.pipe.predict_quantiles(contexts, prediction_length=H, quantile_levels=BOLT_LEVELS)
            return q.float().cpu().numpy()                    # (B, H, 9)
        f = self.pipe.predict(contexts, prediction_length=H)
        return f.float().cpu().numpy().transpose(0, 2, 1)      # (B, 9, H) -> (B, H, 9)

    def predict_batch(self, y, ts, origins) -> np.ndarray:
        out = []
        origins = np.asarray(origins)
        for i in range(0, len(origins), self.batch):
            ctx = [torch.tensor(y[max(0, t - self.context + 1) : t + 1], dtype=torch.float32)
                   for t in origins[i : i + self.batch]]
            out.append(self._predict(ctx))
        b = np.concatenate(out)                                # (N, H, 9)
        res = np.empty(b.shape[:2] + (len(QUANTILES),))
        for k, tau in enumerate(QUANTILES):
            pos = np.interp(min(tau, 0.9), BOLT_LEVELS, np.arange(9))   # 0.75 -> between 0.7 and 0.8
            lo, hi = int(np.floor(pos)), int(np.ceil(pos))
            w = pos - lo
            res[..., k] = (1 - w) * b[..., lo] + w * b[..., hi]
        return monotone(res)

    def infer_ms(self, y, ts, t) -> float:
        self.predict_batch(y, ts, np.array([t]))
        t0 = time.perf_counter()
        for _ in range(5):
            self.predict_batch(y, ts, np.array([t]))
        return (time.perf_counter() - t0) / 5 * 1000
