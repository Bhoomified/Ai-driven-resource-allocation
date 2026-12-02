"""Downloading the raw traces and turning them into one standard format.

Standard trace file: data/processed/<name>.csv with columns
    ts   timestamp of the minute
    y    requests (invocations) in that minute

Standard forecast file: results/forecasts/<model>__<trace>.parquet with columns
    t, h, y, q10, q50, q75, q90, q95, q98
"""

from __future__ import annotations

import gzip
import re
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .interfaces import Q_COLS

AZURE_URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/"
             "azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz")
NASA_URLS = [
    "ftp://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz",
    "ftp://ita.ee.lbl.gov/traces/NASA_access_log_Aug95.gz",
]
AZURE_START = "2019-07-15"   # relative clock: only minute-of-day and day index matter


# ------------------------------------------------------------------ download

def _fetch(url: str, target: Path) -> Path:
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"already have {target.name}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, target)
    return target


def download_azure(raw_dir: str | Path) -> Path:
    raw_dir = Path(raw_dir)
    if len(list(raw_dir.glob("invocations_per_function_md.anon.d*.csv"))) == 14:
        return raw_dir
    archive = _fetch(AZURE_URL, raw_dir / "azurefunctions-dataset2019.tar.xz")
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if "invocations_per_function" in m.name]
        for m in members:
            m.name = Path(m.name).name          # flatten, and never write outside raw_dir
            tar.extract(m, raw_dir)
    print(f"extracted {len(members)} invocation files to {raw_dir}")
    return raw_dir


def download_nasa(raw_dir: str | Path) -> Path:
    raw_dir = Path(raw_dir)
    for url in NASA_URLS:
        try:
            _fetch(url, raw_dir / Path(url).name)
        except Exception as exc:
            raise RuntimeError(
                f"{url} failed ({exc}). Download the two NASA_access_log_*95.gz files by hand "
                f"(see the Phase 1 plan for mirrors) and put them in {raw_dir}."
            ) from exc
    return raw_dir


# ------------------------------------------------------------------ Azure

def azure_app_series(raw_dir, n_apps=5, trigger="http", min_active=0.9, days=14) -> dict[str, pd.DataFrame]:
    """Per-minute invocations of the busiest, steadily active apps.

    Functions are filtered by trigger and summed per app. An app is kept only
    if it appears on every day and has traffic in at least `min_active` of all
    minutes; the `n_apps` busiest of those are returned.
    """
    raw_dir = Path(raw_dir)
    minute_cols = [str(i) for i in range(1, 1441)]
    per_day = []
    for d in range(1, days + 1):
        f = raw_dir / f"invocations_per_function_md.anon.d{d:02d}.csv"
        parts = []
        for chunk in pd.read_csv(f, chunksize=20_000):
            chunk = chunk[chunk["Trigger"] == trigger]
            parts.append(chunk.groupby("HashApp")[minute_cols].sum())
        day = pd.concat(parts).groupby(level=0).sum().astype("float32")
        per_day.append(day)
        print(f"day {d:02d}: {len(day):,} {trigger} apps")
    common = set(per_day[0].index)
    for day in per_day[1:]:
        common &= set(day.index)
    common = sorted(common)
    full = np.concatenate([day.loc[common].to_numpy() for day in per_day], axis=1)   # apps x minutes
    active = (full > 0).mean(axis=1)
    total = full.sum(axis=1)
    keep = np.where(active >= min_active)[0]
    order = keep[np.argsort(-total[keep])][:n_apps]
    if len(order) < n_apps:
        print(f"only {len(order)} apps pass min_active={min_active}")
    ts = pd.date_range(AZURE_START, periods=full.shape[1], freq="min")
    out = {}
    for k, row in enumerate(order):
        out[f"azure_app{k}"] = pd.DataFrame({"ts": ts, "y": full[row].astype(float)})
        print(f"azure_app{k}: mean {full[row].mean():.1f}/min, active {active[row]:.2%}")
    return out


# ------------------------------------------------------------------ NASA

_LINE = re.compile(r'\[(\d{2}/\w{3}/\d{4}:\d{2}:\d{2}):\d{2} [^\]]*\] ".*" \d{3} (?:\d+|-)\s*$')


def nasa_series(raw_dir) -> pd.DataFrame:
    counts = defaultdict(int)
    for f in sorted(Path(raw_dir).glob("NASA_access_log_*95.gz")):
        with gzip.open(f, "rt", encoding="latin-1", errors="replace") as fh:
            for line in fh:
                m = _LINE.search(line)
                if m:
                    counts[m.group(1)] += 1
    s = pd.Series(counts)
    s.index = pd.to_datetime(s.index, format="%d/%b/%Y:%H:%M")
    s = s.sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="min")
    s = s.reindex(full, fill_value=0)       # zeros include the Aug 1-3 hurricane shutdown
    return pd.DataFrame({"ts": s.index, "y": s.to_numpy(dtype=float)})


# ------------------------------------------------------------------ standard files

def save_trace(df: pd.DataFrame, name: str, out_dir="data/processed") -> Path:
    p = Path(out_dir) / f"{name}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    df[["ts", "y"]].to_csv(p, index=False)
    return p


def load_trace(name: str, data_dir="data/processed"):
    df = pd.read_csv(Path(data_dir) / f"{name}.csv", parse_dates=["ts"])
    return df["y"].to_numpy(dtype=float), pd.DatetimeIndex(df["ts"])


def list_traces(data_dir="data/processed") -> list[str]:
    return sorted(p.stem for p in Path(data_dir).glob("*.csv"))


def splits(name: str, ts: pd.DatetimeIndex, cfg: dict) -> dict[str, tuple[int, int]]:
    """Index ranges [start, stop) of train / val / test for a trace."""
    if name.startswith("azure"):
        a = cfg["traces"]["azure"]

        def rng(days):
            return ((days[0] - 1) * 1440, days[1] * 1440)
        return {"train": rng(a["train_days"]), "val": rng(a["val_days"]), "test": rng(a["test_days"])}
    n = cfg["traces"]["nasa"]
    v = int(np.searchsorted(ts, pd.Timestamp(n["val_start"])))
    t = int(np.searchsorted(ts, pd.Timestamp(n["test_start"])))
    return {"train": (0, v), "val": (v, t), "test": (t, len(ts))}


def inject_level_shift(y: np.ndarray, start: int, factor: float) -> np.ndarray:
    out = y.copy()
    out[start:] = np.round(out[start:] * factor)
    return out


def write_forecasts(path, origins: np.ndarray, Q: np.ndarray, y: np.ndarray) -> Path:
    """Q: (N, H, len(QUANTILES)) for forecasts issued at `origins`."""
    N, H, _ = Q.shape
    t = np.repeat(origins, H)
    h = np.tile(np.arange(1, H + 1), N)
    target = t + h
    yt = np.where(target < len(y), y[np.minimum(target, len(y) - 1)], np.nan)
    df = pd.DataFrame({"t": t, "h": h, "y": yt})
    for i, c in enumerate(Q_COLS):
        df[c] = Q[:, :, i].reshape(-1).astype("float32")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_forecasts(path):
    """Back to (origins, Q) with Q of shape (N, H, len(QUANTILES))."""
    df = pd.read_parquet(path).sort_values(["t", "h"])
    origins = df["t"].unique()
    H = df["h"].max()
    Q = df[Q_COLS].to_numpy().reshape(len(origins), H, len(Q_COLS))
    return origins, Q


def synthetic_azure(raw_dir, n_apps=8, days=14, seed=0):
    """Writes small fake files in the Azure format (used by tests and smoke runs)."""
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    minute = np.arange(1440)
    for d in range(1, days + 1):
        rows = []
        for a in range(n_apps):
            base = 20 * (a + 1) * (1.2 + np.sin((minute / 1440 - 0.3) * 2 * np.pi))
            for f in range(2):
                trig = "http" if f == 0 or a % 3 else "timer"
                rows.append([f"o{a}", f"app{a}", f"fn{a}_{f}", trig, *rng.poisson(base / 2)])
        cols = ["HashOwner", "HashApp", "HashFunction", "Trigger"] + [str(i) for i in range(1, 1441)]
        pd.DataFrame(rows, columns=cols).to_csv(raw_dir / f"invocations_per_function_md.anon.d{d:02d}.csv", index=False)
    return raw_dir
