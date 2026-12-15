# Storage and workload separation

SQLite stores experiment files in a local metadata catalog. Parquet carries the common schema and predictions. DuckDB reads Parquet and also exercises an embedded table. PostgreSQL and TimescaleDB use psycopg, with a hypertable for the latter. InfluxDB uses its 1.x HTTP interface. Redis is an expendable key-value workload and MongoDB a document workload. Neither is required for controller decisions. Prometheus remains the cluster metrics collector.

The storage benchmark covers timestamp, demand and forecast. Full live telemetry persistence, production retention, authenticated multi-user storage and automated crash recovery remain open. Only the disposable loopback profile uses trust authentication. Do not expose those ports or use sensitive records.
