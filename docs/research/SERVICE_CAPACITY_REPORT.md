# Local HTTP profiles

The recorded run scheduled 12,000 requests with 12,000 successful responses. Five service types ran with one and two independent Uvicorn processes. Database workloads used a deterministic 80/20 read/write schedule with fixed database instances. CPU work used PBKDF2. Each offered rate of 40, 160 and 400 requests/s lasted two seconds. Latency includes scheduling delay from the planned send time. Throughput uses successful responses divided by the larger of elapsed time and planned duration. See profiles.csv for p50, p95, p99, failures and operation latency.

All services passed the highest tested rate under a 50 ms p95 and 99% success threshold. This is a lower bound on short-run capacity. It does not locate saturation. A preliminary PostgreSQL placeholder error was fixed and the failed trial excluded. TimescaleDB was measured separately after initialization.

For the simulation only, use the smaller of this passing rate and 500 divided by single-worker p95 operation milliseconds at 160 requests/s. The second term assumes 50% utilization of a serial handler. This exploratory assumption was introduced after observing a common rate ceiling. It yields 227 requests/s for compute, 283 for MongoDB and 400 for the other services. Database wait, connection pool utilization and application CPU were not independently isolated.
