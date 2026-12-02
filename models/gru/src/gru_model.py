"""Approach B (Sneha): small sequence models with quantile outputs.

One *global* model is trained on several traces at once (all Azure apps), on
load relative to its recent level. The same class builds three architectures
of similar size so they can be compared fairly: GRU (main), LSTM, Transformer.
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
from kubecast.features import seq_windows
from kubecast.interfaces import H, QUANTILES


class SeqQuantileNet(nn.Module):
    def __init__(self, arch="gru", n_in=3, hidden=64, layers=2, horizon=H, n_q=len(QUANTILES), dropout=0.1):
        super().__init__()
        self.arch, self.horizon, self.n_q = arch, horizon, n_q
        if arch in ("gru", "lstm"):
            rnn = nn.GRU if arch == "gru" else nn.LSTM
            self.body = rnn(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        elif arch == "transformer":
            self.inp = nn.Linear(n_in, hidden)
            enc = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout, batch_first=True)
            self.body = nn.TransformerEncoder(enc, num_layers=layers)
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon * n_q))

    def forward(self, x):
        if self.arch == "transformer":
            z = self.body(self.inp(x))[:, -1]
        else:
            z = self.body(x)[0][:, -1]
        z = self.head(z).view(-1, self.horizon, self.n_q)
        base, rest = z[..., :1], nn.functional.softplus(z[..., 1:])
        return torch.cat([base, base + torch.cumsum(rest, -1)], -1)      # quantiles never cross


def pinball_loss(pred, target, quantiles):
    q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
    d = target.unsqueeze(-1) - pred
    return torch.maximum(q * d, (q - 1) * d).mean()


class SeqForecaster:
    def __init__(self, arch="gru", window=120, hidden=64, layers=2, lr=1e-3, epochs=20, batch=512, patience=4, seed=42):
        self.arch, self.window = arch, window
        self.hp = dict(hidden=hidden, layers=layers, lr=lr, epochs=epochs, batch=batch, patience=patience, seed=seed)
        self.name = arch
        self.net = None
        self.train_seconds = 0.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _stack(self, items):
        xs, ys = [], []
        for y, ts, (lo, hi) in items:
            o = np.arange(max(lo, 1), hi - H)
            x, tgt, _ = seq_windows(y, ts, o, self.window, H)
            ok = ~np.isnan(tgt).any(1)
            xs.append(x[ok])
            ys.append(tgt[ok])
        return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))

    def fit(self, train_items, val_items, verbose=True):
        """train_items / val_items: list of (y, ts, (start, stop))."""
        torch.manual_seed(self.hp["seed"])
        np.random.seed(self.hp["seed"])
        t0 = time.time()
        Xtr, Ytr = self._stack(train_items)
        Xva, Yva = self._stack(val_items)
        self.net = SeqQuantileNet(self.arch, hidden=self.hp["hidden"], layers=self.hp["layers"]).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.hp["lr"])
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.hp["epochs"]):
            self.net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), self.hp["batch"]):
                b = perm[i : i + self.hp["batch"]]
                opt.zero_grad()
                loss = pinball_loss(self.net(Xtr[b].to(self.device)), Ytr[b].to(self.device), QUANTILES)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            val = self._loss(Xva, Yva)
            if verbose:
                print(f"{self.arch} epoch {ep + 1}: val pinball {val:.4f}")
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
    def _loss(self, X, Y):
        self.net.eval()
        tot = 0.0
        for i in range(0, len(X), 4096):
            xb, yb = X[i : i + 4096].to(self.device), Y[i : i + 4096].to(self.device)
            tot += pinball_loss(self.net(xb), yb, QUANTILES).item() * len(xb)
        return tot / len(X)

    @torch.no_grad()
    def predict_batch(self, y, ts, origins) -> np.ndarray:
        self.net.eval()
        x, _, base = seq_windows(y, ts, np.asarray(origins), self.window, H)
        out = []
        for i in range(0, len(x), 4096):
            out.append(self.net(torch.from_numpy(x[i : i + 4096]).to(self.device)).cpu().numpy())
        q = np.concatenate(out) + base[:, None, None]
        return monotone(np.expm1(q))

    def infer_ms(self, y, ts, t) -> float:
        lo = max(0, t - self.window - 5)
        yy, tt, o = y[lo : t + 1], ts[lo : t + 1], np.array([t - lo])
        self.predict_batch(yy, tt, o)
        t0 = time.perf_counter()
        for _ in range(20):
            self.predict_batch(yy, tt, o)
        return (time.perf_counter() - t0) / 20 * 1000

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), out / f"{self.arch}.pt")
        (out / f"{self.arch}_meta.json").write_text(json.dumps({"arch": self.arch, "window": self.window, **self.hp}, indent=2))

    @classmethod
    def load(cls, in_dir, arch="gru"):
        meta = json.loads((Path(in_dir) / f"{arch}_meta.json").read_text())
        m = cls(arch, meta["window"], meta["hidden"], meta["layers"])
        m.net = SeqQuantileNet(arch, hidden=meta["hidden"], layers=meta["layers"]).to(m.device)
        m.net.load_state_dict(torch.load(Path(in_dir) / f"{arch}.pt", map_location=m.device))
        return m
