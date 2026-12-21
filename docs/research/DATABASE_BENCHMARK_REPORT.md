# Storage measurements

Use results/extension/database_benchmarks.csv with ingestion_latency.csv, query_latency.csv and database_resource_usage.csv. All five stores received 1,200 records from the same app0 ten-minute predictions, using a common artificial seconds index. Time the first 100 individual inserts and ten batches of 100. Schedule 40 overlapping 60-record count and mean checks concurrently with a final 100 inserts. Close and reopen the client, then verify the total. Queries include client-side checks. Concurrent task scheduling does not guarantee overlap at every sample.

|Engine|Batch records/s|p95 checked read, ms|
|---|---:|---:|
|SQLite|55,958|0.081|
|DuckDB|1,094|2.425|
|PostgreSQL|45,875|0.777|
|TimescaleDB|14,576|0.646|
|InfluxDB|53,228|2.195|

SQL tables use a timestamp primary key. Timescale uses 86,400-second chunks. InfluxDB uses its native time index. Drivers use defaults for durability, compression and retention. DuckDB uses executemany with its default transaction behavior. These differences and a single short run preclude a universal ranking. Client CPU and RSS exclude server processes. File sizes cover embedded databases only. Server restart, crash durability, instrumentation overhead and sustained-load saturation were not evaluated.
