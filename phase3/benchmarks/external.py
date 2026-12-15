"""Independent evaluation at the native five-minute resolution of NAB ELB."""

import hashlib
import io
import urllib.request
import numpy as np
import pandas as pd
from phase3.datasets import OUT, ROOT
from phase3.forecasting import Model, LEVELS, score

URL = "https://raw.githubusercontent.com/numenta/NAB/master/data/realAWSCloudwatch/elb_request_count_8c0756.csv"
SHA = "74c26574a01ca9fb89dddb5021e2e13c3a93eb25dc640438a9acb1ceb00f1021"
DAY = 288
TRAIN, TEST = 9 * DAY, 11 * DAY


def fetch():
    p = ROOT / "data/raw/elb_request_count_8c0756.csv"
    if p.exists():
        blob = p.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as src:
            blob = src.read(500000)
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Unexpected NAB snapshot")
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(blob)
    raw = pd.read_csv(io.BytesIO(blob), parse_dates=["timestamp"]).set_index(
        "timestamp"
    )
    if not raw.index.is_monotonic_increasing or raw.index.has_duplicates:
        raise ValueError("Non-unique or unordered time axis")
    return raw.value.asfreq("5min")


def windows(y, h, start, stop):
    t = np.arange(max(DAY, start), stop - h)
    # Require all context, intermediate steps, target, and seasonal feature.
    complete = y[t[:, None] + np.arange(-29, h + 1)]
    t = t[np.isfinite(complete).all(1) & np.isfinite(y[t - DAY + h])]
    hist = y[t[:, None] + np.arange(-29, 1)]
    scale = np.maximum(hist.mean(1), 1.0)
    x = np.column_stack([hist, y[t - DAY + h], hist.std(1)]) / scale[:, None]
    return x, y[t + h] / scale, scale, t


def evaluate():
    out = OUT / "external"
    out.mkdir(parents=True, exist_ok=False)
    elb = fetch()
    y = elb.to_numpy()
    azure = [
        pd.read_csv(ROOT / f"data/processed/azure_app{k}.csv")
        .y.to_numpy()
        .reshape(-1, 5)
        .sum(1)
        for k in range(5)
    ]
    results = []
    for h in (1, 2, 3, 6):

        def build(traces, i, j):
            parts = [windows(values, h, i, j) for values in traces]
            return [np.concatenate(arrays) for arrays in list(zip(*parts))[:2]]

        x, a, scale, t = windows(y, h, TEST, len(y))
        actual = y[t + h]
        raw = abs(actual - y[t])
        for source, traces in [("azure2019", azure), ("aws", [y])]:
            batch = build(traces, 0, TRAIN) + build(traces, TRAIN, TEST)
            for name, params in [
                ("Persistence", {}),
                ("Yesterday", {}),
                ("LightGBM", dict(max_depth=5, n_estimators=60, learning_rate=0.06)),
                ("MLP", dict(width=32, lr=0.003)),
            ]:
                m = Model(name, params).fit(*batch)
                m.save(out / f"{source}-{name}-{h}.pkl")
                for protocol in (
                    ["zero-shot", "few-shot"] if source == "azure2019" else ["local"]
                ):
                    if protocol == "few-shot":
                        v, b = build([y], TEST - DAY, TEST)
                        m.offset = np.quantile(b - m.predict(v), LEVELS)
                    q = m.predict_quantiles(x) * scale[:, None]
                    metrics = score(actual, q)
                    results.append(
                        dict(
                            protocol=protocol,
                            horizon_minutes=h * 5,
                            model=name,
                            n=len(t),
                            naive_wape=raw.sum() / actual.sum(),
                            relative_mae=metrics["mae"] / raw.mean(),
                            **metrics,
                        )
                    )
                    pd.DataFrame(
                        q, columns=["q10", "q50", "q75", "q90", "q95", "q98"]
                    ).assign(
                        origin=elb.index[t], target=elb.index[t + h], actual=actual
                    ).to_parquet(out / f"{protocol}-{name}-{h}.parquet", index=False)
    pd.DataFrame(results).to_csv(out / "elb.csv", index=False)


if __name__ == "__main__":
    evaluate()
