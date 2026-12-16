"""Fetch bounded public samples and export only aggregate, non-identifying data."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
URLS = {
    "nasa": "https://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz",
    "alibaba": "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2022MicroservicesTraces/"
    "NodeMetricsUpdate/NodeMetricsUpdate_0.tar.gz",
}


def nasa(path):
    counts = defaultdict(Counter)
    bad = 0
    pattern = re.compile(
        rb'\[(\d\d)/Jul/1995:(\d\d):(\d\d):\d\d (-\d{4})\] "[^"]*" (\d{3}) '
    )
    with gzip.open(path, "rb") as src:
        for line in src:
            match = pattern.search(line)
            if not match:
                bad += 1
                continue
            day, hour, minute, offset, status = match.groups()
            counts[(day, hour, minute, offset)][int(status) >= 400] += 1
    for key, c in sorted(counts.items()):
        stamp = datetime.strptime(b" ".join(key).decode(), "%d %H %M %z").replace(
            year=1995, month=7
        )
        yield dict(
            minute_utc=stamp.astimezone(timezone.utc).isoformat(),
            requests=sum(c.values()),
            errors=c[True],
        )
    print("Unparsed NASA lines:", bad)


def alibaba(path):
    totals = defaultdict(lambda: [0, 0.0, 0.0])
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(
                (".csv", ".txt")
            ):
                continue
            with io.TextIOWrapper(
                archive.extractfile(member), encoding="utf-8-sig"
            ) as src:
                reader = csv.DictReader(src)
                if not {
                    "timestamp",
                    "nodeid",
                    "cpu_utilization",
                    "memory_utilization",
                }.issubset(reader.fieldnames or []):
                    continue
                for row in reader:
                    t = int(row["timestamp"])
                    if t < 0 or t >= 3600000:
                        continue
                    key = t, row["nodeid"]
                    if key in seen:
                        continue
                    seen.add(key)
                    a, b = (
                        float(row["cpu_utilization"]),
                        float(row["memory_utilization"]),
                    )
                    if not all(math.isfinite(v) and v >= 0 for v in (a, b)):
                        continue
                    z = totals[t]
                    z[0] += 1
                    z[1] += a
                    z[2] += b
    for t, (n, a, b) in sorted(totals.items()):
        yield dict(
            timestamp_ms=t, nodes=n, cpu_utilization=a / n, memory_utilization=b / n
        )


def fetch(name, max_mib=None):
    if max_mib is None:
        max_mib = 2048 if name == "alibaba" else 256
    if max_mib <= 0:
        raise ValueError("Download limit must be positive")
    folder = ROOT / "data/raw"
    folder.mkdir(exist_ok=True, parents=True)
    url = URLS[name]
    final = folder / url.split("/")[-1]
    path = final
    if not final.exists():
        path = final.with_suffix(".partial")
        print(f"Downloading {final.name} (limit {max_mib} MiB)", flush=True)
        try:
            subprocess.run(
                [
                    "curl", "-fL", "--progress-bar", "--retry", "2",
                    "--max-filesize", str(max_mib * 1024**2),
                    "--max-time", "3600", "-o", str(path), url,
                ],
                check=True,
            )
        except subprocess.CalledProcessError as error:
            path.unlink(missing_ok=True)
            if error.returncode == 63:
                raise SystemExit(
                    f"Archive exceeds {max_mib} MiB. Check available disk space "
                    f"before retrying with --max-mib {max_mib * 2}."
                ) from None
            raise SystemExit(f"Download failed (curl {error.returncode}).") from None
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    with gzip.open(path, "rb") as src:
        while src.read(1024 * 1024):
            pass
    rows = list((nasa if name == "nasa" else alibaba)(path))
    if not rows:
        raise ValueError(
            "No records matching the documented schema. Do not use this file as evidence."
        )
    if path != final:
        path.rename(final)
    out = ROOT / "results/runs" / (name + "-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    with (out / "minutes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "source.json").write_text(
        json.dumps(dict(source=url, sha256=checksum, rows=len(rows)), indent=2)
    )
    print("Saved", len(rows), "observed intervals in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=URLS)
    parser.add_argument("--max-mib", type=int, help="Compressed download limit in MiB")
    args = parser.parse_args()
    if args.max_mib is not None and args.max_mib <= 0:
        parser.error("--max-mib must be positive")
    fetch(args.name, args.max_mib)
