import os
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import numpy as np
import pandas as pd
import psutil
import duckdb
from phase3.datasets import OUT
from phase3.storage import Store


def benchmark(engine, records):
    store = Store(engine, OUT)
    cpu = time.process_time()
    ingestion = []
    queries = []

    def timed(fn):
        tick = time.perf_counter()
        fn()
        return (time.perf_counter() - tick) * 1000

    for lo, hi, batch in [(0, 100, 1), (100, 1100, 100)]:
        for i in range(lo, hi, batch):
            ingestion.append(
                [engine, batch, timed(lambda: store.put(records[i : i + batch]))]
            )
    reader = copy(store)

    def reads():
        reader.open()
        for i in range(40):
            a, b = records[i][0], records[i + 60][0]

            def check():
                count, avg = reader.aggregate(a, b)
                assert count == 60 and np.isclose(
                    avg, np.mean([r[1] for r in records[i : i + 60]])
                )

            queries.append([engine, timed(check)])
        reader.close()

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(reads)
        store.put(records[1100:])
        job.result()
    store.close()
    store.open()
    assert store.aggregate(records[0][0], records[-1][0] + 60)[0] == len(records)
    store.close()
    ms = np.array([v[1] for v in queries])
    result = dict(
        engine=engine,
        version=store.version,
        rows=len(records),
        reopened=True,
        single_rps=1e5 / sum(r[2] for r in ingestion[:100]),
        batch_rps=1e6 / sum(r[2] for r in ingestion[100:]),
        read_rps=1000 / ms.mean(),
        p50_ms=np.median(ms),
        p95_ms=np.quantile(ms, 0.95),
        p99_ms=np.quantile(ms, 0.99),
        client_cpu_s=time.process_time() - cpu,
        client_rss_mb=psutil.Process().memory_info().rss / 1e6,
        file_bytes=store.file.stat().st_size if store.file.exists() else None,
    )
    return result, ingestion, queries


if __name__ == "__main__":
    path = OUT / "checkpoints/within-azure_app0-10.parquet"
    rows = duckdb.sql(
        f"select 1609459200+60*target,actual,LightGBM_q50 from read_parquet('{path}') order by target limit 1200"
    ).fetchall()
    results, ingestion, queries = [], [], []
    for engine in os.getenv("KC_ENGINES", "sqlite duckdb").split():
        res, w, q = benchmark(engine, rows)
        print(res, flush=True)
        results.append(res)
        ingestion.extend(w)
        queries.extend(q)
        df = pd.DataFrame(results)
        df.to_csv(OUT / "database_benchmarks.csv", index=False)
        df[["engine", "client_cpu_s", "client_rss_mb", "file_bytes"]].to_csv(
            OUT / "database_resource_usage.csv", index=False
        )
        pd.DataFrame(ingestion, columns=["engine", "batch", "ms"]).to_csv(
            OUT / "ingestion_latency.csv", index=False
        )
        pd.DataFrame(queries, columns=["engine", "ms"]).to_csv(
            OUT / "query_latency.csv", index=False
        )
