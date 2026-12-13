"""Phase 2 sequence forecaster.

Changes over Phase 1 (SeqForecaster):
  * extra input channel: the same window one day earlier (daily seasonality)
  * "future-known" inputs fed straight into the output head: yesterday's load at each of
    the H target minutes and their time of day (the GRU no longer has to remember a whole day)
  * dropout / width / window length are parameters for the tuning grid
  * cosine learning-rate schedule
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from kubecast.conformal import monotone
from kubecast.interfaces import H, QUANTILES

DAY = 1440


def level(y, k=60):
    c = np.concatenate([[0.0], np.cumsum(y, dtype=float)])
    t = np.arange(len(y)); lo = np.maximum(t + 1 - k, 0)
    return np.maximum((c[t + 1] - c[lo]) / (t + 1 - lo), 1.0)


def windows_v2(y, ts, origins, window, horizon, use_yday=True):
    """x: (N, W, C) past channels; f: (N, H, F) future-known features; target: (N, H); base: (N,)"""
    lev, ly = level(y), np.log1p(y)
    n = len(y)
    mod = (ts.hour * 60 + ts.minute).to_numpy()
    s, c = np.sin(2 * np.pi * mod / DAY), np.cos(2 * np.pi * mod / DAY)
    base = np.log1p(lev[origins])[:, None]
    idx = np.clip(origins[:, None] + np.arange(-window + 1, 1)[None, :], 0, n - 1)
    ch = [ly[idx] - base, s[idx], c[idx]]
    tgt_idx = origins[:, None] + np.arange(1, horizon + 1)[None, :]
    ti = np.minimum(tgt_idx, n - 1)
    fut = [s[ti], c[ti]]
    if use_yday:
        yi = np.clip(idx - DAY, 0, n - 1)
        ch.append(np.where(idx >= DAY, ly[yi], ly[idx]) - base)
        yt = np.clip(ti - DAY, 0, n - 1)
        fut.append(np.where(ti >= DAY, ly[yt], base) - base)
    x = np.stack(ch, -1).astype(np.float32)
    f = np.stack(fut, -1).astype(np.float32)
    target = np.where(tgt_idx < n, ly[ti], np.nan) - base
    return x, f, target.astype(np.float32), base[:, 0]


class SeqQuantileNetV2(nn.Module):
    def __init__(self, arch="gru", n_in=4, n_fut=3, hidden=64, layers=2, horizon=H, n_q=len(QUANTILES), dropout=0.1):
        super().__init__()
        self.arch, self.horizon, self.n_q = arch, horizon, n_q
        if arch in ("gru", "lstm"):
            self.body = (nn.GRU if arch == "gru" else nn.LSTM)(n_in, hidden, num_layers=layers, batch_first=True,
                                                               dropout=dropout if layers > 1 else 0)
        elif arch == "transformer":
            self.inp = nn.Linear(n_in, hidden)
            self.pos = nn.Parameter(torch.zeros(1, 512, hidden))
            enc = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout, batch_first=True)
            self.body = nn.TransformerEncoder(enc, num_layers=layers)
        else:
            raise ValueError(arch)
        self.drop = nn.Dropout(dropout)
        # per-horizon head: [summary of the past, future-known features of minute t+h, h embedding]
        self.hemb = nn.Embedding(horizon, 8)
        self.head = nn.Sequential(nn.Linear(hidden + n_fut + 8, hidden), nn.ReLU(), nn.Linear(hidden, n_q))

    def forward(self, x, f):
        if self.arch == "transformer":
            z = self.body(self.inp(x) + self.pos[:, -x.shape[1]:])[:, -1]
        else:
            z = self.body(x)[0][:, -1]
        z = self.drop(z).unsqueeze(1).expand(-1, self.horizon, -1)
        he = self.hemb.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
        out = self.head(torch.cat([z, f, he], -1))
        base, rest = out[..., :1], nn.functional.softplus(out[..., 1:])
        return torch.cat([base, base + torch.cumsum(rest, -1)], -1)


def pinball_loss(pred, target, quantiles):
    q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
    d = target.unsqueeze(-1) - pred
    return torch.maximum(q * d, (q - 1) * d).mean()


class SeqForecasterV2:
    def __init__(self, arch="gru", window=120, hidden=64, layers=2, dropout=0.1, lr=2e-3, epochs=15, batch=512,
                 patience=3, use_yday=True, seed=42, threads=None):
        self.arch, self.window, self.use_yday = arch, window, use_yday
        self.hp = dict(hidden=hidden, layers=layers, dropout=dropout, lr=lr, epochs=epochs, batch=batch,
                       patience=patience, seed=seed)
        self.name = f"{arch}_v2"
        self.net, self.train_seconds, self.history = None, 0.0, []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if threads:
            torch.set_num_threads(threads)

    def _stack(self, items):
        xs, fs, ys = [], [], []
        for y, ts, (lo, hi) in items:
            o = np.arange(max(lo, 1), hi - H)
            x, f, t, _ = windows_v2(y, ts, o, self.window, H, self.use_yday)
            ok = ~np.isnan(t).any(1)
            xs.append(x[ok]); fs.append(f[ok]); ys.append(t[ok])
        return [torch.from_numpy(np.concatenate(a)) for a in (xs, fs, ys)]

    def _net(self):
        return SeqQuantileNetV2(self.arch, n_in=4 if self.use_yday else 3, n_fut=3 if self.use_yday else 2,
                                hidden=self.hp["hidden"], layers=self.hp["layers"], dropout=self.hp["dropout"]).to(self.device)

    def fit(self, train_items, val_items, verbose=True):
        torch.manual_seed(self.hp["seed"]); np.random.seed(self.hp["seed"])
        t0 = time.time()
        Xtr, Ftr, Ytr = self._stack(train_items)
        Xva, Fva, Yva = self._stack(val_items)
        self.net = self._net()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.hp["lr"], weight_decay=1e-4)
        steps = self.hp["epochs"] * ((len(Xtr) + self.hp["batch"] - 1) // self.hp["batch"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.hp["lr"], total_steps=steps)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.hp["epochs"]):
            self.net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), self.hp["batch"]):
                b = perm[i:i + self.hp["batch"]]
                opt.zero_grad()
                loss = pinball_loss(self.net(Xtr[b].to(self.device), Ftr[b].to(self.device)), Ytr[b].to(self.device), QUANTILES)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step(); sched.step()
            val = self._loss(Xva, Fva, Yva)
            self.history.append(val)
            if verbose:
                print(f"{self.name} epoch {ep + 1}: val pinball {val:.4f}", flush=True)
            if val < best - 1e-5:
                best, best_state, bad = val, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.hp["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.train_seconds = time.time() - t0
        return self

    @torch.no_grad()
    def _loss(self, X, F, Y):
        self.net.eval(); tot = 0.0
        for i in range(0, len(X), 4096):
            tot += pinball_loss(self.net(X[i:i + 4096].to(self.device), F[i:i + 4096].to(self.device)),
                                Y[i:i + 4096].to(self.device), QUANTILES).item() * len(X[i:i + 4096])
        return tot / len(X)

    @torch.no_grad()
    def predict_batch(self, y, ts, origins):
        self.net.eval()
        x, f, _, base = windows_v2(y, ts, np.asarray(origins), self.window, H, self.use_yday)
        out = [self.net(torch.from_numpy(x[i:i + 4096]).to(self.device), torch.from_numpy(f[i:i + 4096]).to(self.device)).cpu().numpy()
               for i in range(0, len(x), 4096)]
        return monotone(np.expm1(np.concatenate(out) + base[:, None, None]))

    def infer_ms(self, y, ts, t):
        lo = max(0, t - self.window - DAY - 20)
        yy, tt, o = y[lo:t + 1], ts[lo:t + 1], np.array([t - lo])
        self.predict_batch(yy, tt, o)
        t0 = time.perf_counter()
        for _ in range(20):
            self.predict_batch(yy, tt, o)
        return (time.perf_counter() - t0) / 20 * 1000

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def save(self, out_dir):
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), out / f"{self.name}.pt")
        (out / f"{self.name}_meta.json").write_text(json.dumps({"arch": self.arch, "window": self.window,
                                                                "use_yday": self.use_yday, **self.hp}, indent=2))

    @classmethod
    def load(cls, in_dir, arch="gru"):
        meta = json.loads((Path(in_dir) / f"{arch}_v2_meta.json").read_text())
        m = cls(arch, meta["window"], meta["hidden"], meta["layers"], meta["dropout"], use_yday=meta["use_yday"])
        m.net = m._net()
        m.net.load_state_dict(torch.load(Path(in_dir) / f"{arch}_v2.pt", map_location=m.device))
        return m
