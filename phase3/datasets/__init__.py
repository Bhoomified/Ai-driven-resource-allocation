"""Minute-binned research inputs. Preserve missing values outside event logs."""

import hashlib
import json
import os
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("KC_EXT", "results/runs/extension-local"))
SOURCES = json.loads((ROOT / "configs/datasets/registry.json").read_text())
SHA = "8bb5d1c82e89e467062b6582996232df24edfebadbaf3287a8c985ca178ba92d"
N = 20160


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame(dataset, key, times, values, target="requests", unit="count"):
    ts = pd.DatetimeIndex(times)
    val = np.asarray(values, float)
    if (
        ts.hasnans
        or ts.has_duplicates
        or not (ts.diff()[1:] == pd.Timedelta(minutes=1)).all()
    ):
        raise ValueError("Expected unique consecutive minutes")
    if (val < 0).any() or np.isinf(val).any():
        raise ValueError("Invalid observations")
    return pd.DataFrame(
        dict(
            dataset_id=dataset,
            workload_id=key,
            timestamp=ts,
            interval_seconds=60,
            target_type=target,
            target_value=val,
            target_unit=unit,
            source=SOURCES[dataset],
            quality_flags=np.where(np.isnan(val), "missing", "observed"),
        )
    )


def invocations(path):
    from unrar.cffi import rarfile

    if digest(path) != SHA:
        raise ValueError("Unexpected Azure 2021 revision")
    archive = rarfile.RarFile(str(path))
    counts = np.zeros(N, dtype=int)
    # Only the pinned 305 MB member is decoded. No archive paths are extracted.
    with archive.open(archive.namelist()[0]) as data:
        for chunk in pd.read_csv(
            data, usecols=["end_timestamp", "duration"], chunksize=50000
        ):
            if chunk.isna().any().any() or (chunk.duration < 0).any():
                raise ValueError("Bad invocation")
            minute = np.floor((chunk.end_timestamp - chunk.duration) / 60).astype(int)
            counts += np.bincount(minute[minute.between(0, N - 1)], minlength=N)
    return frame(
        "azure2021",
        "azure2021_all",
        pd.date_range("2021-01-31", periods=N, freq="min"),
        counts,
        "invocations",
    )


def nasa(lines):
    import re
    from collections import Counter

    counts, errors = Counter(), Counter()
    for line in lines:
        m = re.search(r'\[([^\]]+)\] "[^"]*" (\d{3}) ', line)
        if m:
            t = pd.to_datetime(m[1], format="%d/%b/%Y:%H:%M:%S %z", utc=True).floor(
                "min"
            )
            counts[t] += 1
            errors[t] += int(m[2]) >= 400
    series = pd.Series(counts).sort_index().asfreq("min")
    return frame("nasa1995", "nasa", series.index, series.values).assign(
        errors=[errors[t] for t in series.index]
    )


def resource(dataset, key, times, values, metric):
    units = {"cpu": "cores", "memory": "bytes", "request_rate": "requests/s"}
    return frame(dataset, key, times, values, metric, units[metric])


def synthetic():
    t = np.arange(N)
    y = np.random.default_rng(42).poisson(
        50 + 20 * np.sin(2 * np.pi * t / 1440) + t / 500
    )
    y[2000:4000] = 0
    y[6000:6010] *= 8
    y[9000:11000] *= 5
    y[16000:] *= 2
    y = y.astype(float)
    y[17000:17015] = np.nan
    return frame(
        "synthetic",
        "synthetic_stress",
        pd.date_range("2000-01-01", periods=N, freq="min"),
        y,
    )


def prepare():
    folder = OUT / "inputs"
    folder.mkdir(exist_ok=False, parents=True)
    rows = []

    def save(df, checksum):
        key = df.workload_id.iloc[0]
        dest = folder / f"{key}.parquet"
        df.to_parquet(dest, index=False)
        y = df.target_value
        rows.append(
            dict(
                dataset=df.dataset_id.iloc[0],
                workload=key,
                start=df.timestamp.min(),
                end=df.timestamp.max(),
                minutes=len(y),
                target=df.target_type.iloc[0],
                missing=y.isna().sum(),
                mean=y.mean(),
                p99=y.quantile(0.99),
                idle=(y == 0).mean(),
                source_hash=checksum,
                parquet_hash=digest(dest),
            )
        )

    for p in sorted((ROOT / "data/processed").glob("azure*.csv")):
        d = pd.read_csv(p, parse_dates=["ts"])
        if len(d) != N or d.y.isna().any():
            raise ValueError(p)
        save(frame("azure2019", p.stem, d.ts, d.y, "invocations"), digest(p))
    archive = ROOT / "data/raw/azure2021.rar"
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(SOURCES["azure2021"], timeout=90) as response:
            blob = response.read(20000000)
        if hashlib.sha256(blob).hexdigest() != SHA:
            raise ValueError("Download failed integrity check")
        archive.write_bytes(blob)
    save(invocations(archive), SHA)
    save(synthetic(), "generated-42")
    pd.DataFrame(rows).to_csv(OUT / "datasets.csv", index=False)
