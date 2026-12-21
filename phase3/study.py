"""Direct forecast origins are inclusive. Targets belong to the same partition."""

import os
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("KC_RUN", ROOT / "results/phase3"))
TRAIN, TEST, END = 12960, 15840, 20160
LEVELS = np.array([0.1, 0.5, 0.75, 0.9, 0.95, 0.98])
NAMES = ["q10", "q50", "q75", "q90", "q95", "q98"]


def capacity(y):
    return max(1.0, np.quantile(y[:TRAIN], 0.99) / 8)


def features(y, h):
    s = pd.Series(y)
    angle = (s.index + h) * (2 * np.pi / 1440)
    return pd.DataFrame(
        dict(
            now=s,
            lag=s.shift(1),
            yesterday=s.shift(1440 - h),
            mean=s.rolling(15).mean(),
            std=s.rolling(60).std(),
            sine=np.sin(angle),
            cosine=np.cos(angle),
        )
    )


def forecast(y, h, folder):
    x = features(y, h)
    val = np.arange(TRAIN, TEST - h)
    test = np.arange(TEST, END - h)
    predictions = []
    for q, name in zip(LEVELS, NAMES):
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            num_leaves=15,
            n_estimators=60,
            random_state=42,
            n_jobs=2,
            verbosity=-1,
        )
        model.fit(x.iloc[1440 : TRAIN - h], y[1440 + h : TRAIN])
        model.booster_.save_model(str(folder / f"{h}-{name}.txt"))
        correction = np.quantile(y[val + h] - model.predict(x.iloc[val]), q)
        raw = model.predict(x.iloc[test])
        if name == "q90":
            np.save(folder / f"{h}-raw90.npy", raw)
        predictions.append(raw + correction)
        (folder / f"{h}-{name}.offset").write_text(str(correction))
    return test, np.maximum(0, np.sort(np.array(predictions).T, axis=1))


def score(actual, pred):
    err = actual[:, None] - pred
    e = err[:, 1]
    low, high = pred[:, 0], pred[:, 3]
    return dict(
        mae=abs(e).mean(),
        rmse=np.sqrt(np.mean(e**2)),
        bias=e.mean(),
        wape=abs(e).sum() / max(1, actual.sum()),
        pinball=np.maximum(LEVELS * err, (LEVELS - 1) * err).mean(),
        coverage80=((low <= actual) & (actual <= high)).mean(),
        width80=(high - low).mean(),
        interval_score=np.mean(
            high
            - low
            + 10 * (np.maximum(0, low - actual) + np.maximum(0, actual - high))
        ),
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, metadata = [], {}
    for i in range(5):
        app = f"azure_app{i}"
        path = ROOT / f"data/processed/{app}.csv"
        df = pd.read_csv(path, parse_dates=["ts"])
        y = df.y.to_numpy(float)
        if (
            len(y) != END
            or not np.isfinite(y).all()
            or (y < 0).any()
            or not df.ts.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()
        ):
            raise ValueError(app)
        metadata[app] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            capacity=capacity(y),
            zero_fraction=float(np.mean(y == 0)),
        )
        folder = OUT / app
        folder.mkdir(exist_ok=True)
        for h in (3, 5, 10, 15, 30):
            t, p = forecast(y, h, folder)
            a = y[t + h]
            frame = pd.DataFrame(p, columns=NAMES)
            frame = frame.assign(
                origin=df.ts.values[t],
                target=df.ts.values[t + h],
                horizon=h,
                demand=y[t],
                actual=a,
            )
            frame.to_parquet(folder / f"{h}.parquet", index=False)
            for name, pred in [
                ("LightGBM", p),
                ("Persistence", y[t]),
                ("Yesterday", y[t + h - 1440]),
            ]:
                if pred.ndim == 1:
                    pred = np.repeat(pred[:, None], len(LEVELS), axis=1)
                rows.append(dict(app=app, horizon=h, model=name, **score(a, pred)))
        print(app, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "forecast.csv", index=False)
    (OUT / "data.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    run()
