"""Small shared CPU benchmark. Train on apps 0–3, evaluate transfer on app 4."""

import copy
import numpy as np
import pandas as pd
import torch
from models.gru.src.gru_model import SeqQuantileNet, pinball_loss
from .study import ROOT, OUT, TRAIN, TEST, END, LEVELS, NAMES, score


def windows(y, start, end, stride):
    t = np.arange(max(30, start), end - 10, stride)
    w = y[t[:, None] + np.arange(-29, 1)]
    scale = np.maximum(1, w.mean(1))
    x = np.stack(
        [w / scale[:, None], np.broadcast_to(np.linspace(-1, 0, 30), w.shape)], axis=-1
    )
    target = y[t[:, None] + np.arange(1, 11)] / scale[:, None]
    return torch.Tensor(x), torch.Tensor(target), scale, t


def choose(actual, candidates, h):
    """Use only losses for targets observed by the current origin."""
    loss = abs(candidates[:, :, 1] - actual[:, None])
    past = pd.DataFrame(loss).rolling(60, min_periods=1).mean().shift(h)
    index = past.fillna(0).values.argmin(axis=1)
    return candidates[np.arange(len(index)), index], index


def run():
    torch.manual_seed(42)
    traces = [pd.read_csv(ROOT / f"data/processed/azure_app{i}.csv") for i in range(5)]

    def batch(start, end):
        seq = [windows(d.y.values, start, end, 6) for d in traces[:4]]
        return [torch.cat(items) for items in list(zip(*seq))[:2]]

    x, y = batch(0, TRAIN)
    vx, vy = batch(TRAIN, TEST)
    rows = []
    variants = {}
    for arch in ("gru", "lstm", "transformer"):
        model = SeqQuantileNet(arch, n_in=2, hidden=24, layers=1, dropout=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
        best = float("inf")
        for epoch in range(5):
            model.train()
            for indices in torch.randperm(len(y)).split(256):
                optimizer.zero_grad()
                loss = pinball_loss(model(x[indices]), y[indices], LEVELS)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val = float(pinball_loss(model(vx), vy, LEVELS))
            if val < best:
                best, weights = val, copy.deepcopy(model.state_dict())
        model.load_state_dict(weights)
        torch.save(
            dict(state=weights, validation=best), OUT / "azure_app0" / f"{arch}.pt"
        )
        print(arch, best, flush=True)
        for i, d in enumerate(traces):
            app = f"azure_app{i}"
            tx, _, scale, t = windows(d.y.values, TEST, END, 1)
            with torch.no_grad():
                p = torch.cat([model(part)[:, -1] for part in tx.split(256)]).numpy()
            pred = np.maximum(0, p * scale[:, None])
            variants.setdefault(app, {})[arch] = pred
    for i, d in enumerate(traces):
        app = f"azure_app{i}"
        actual = d.y.values[t + 10]
        preds = variants[app]
        if i < 4:
            preds["lgb"] = pd.read_parquet(OUT / app / "10.parquet")[NAMES].values
        mixture = np.stack(list(preds.values()), axis=1)
        preds["mean"] = mixture.mean(axis=1)
        preds["adaptive"], selection = choose(actual, mixture, 10)
        for name, pred in preds.items():
            rows.append(dict(app=app, model=name, **score(actual, pred)))
            pd.DataFrame(pred, columns=NAMES).assign(
                origin=d.ts.values[t],
                target=d.ts.values[t + 10],
                horizon=10,
                actual=actual,
            ).to_parquet(OUT / app / f"{name}-10.parquet")
    pd.DataFrame(rows).to_csv(OUT / "sequence.csv", index=False)


if __name__ == "__main__":
    run()
