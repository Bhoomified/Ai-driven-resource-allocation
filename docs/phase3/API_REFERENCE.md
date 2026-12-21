# HTTP API

GET / returns the portable dashboard. GET /healthz checks the export and returns mode. GET /metrics/ exposes last observation time and completed RPM. GET /api/v1/cluster returns up to 240 accepted frames or HTTP 503 when unavailable or older than two intervals.

POST /api/v1/observe accepts the operator schema in live mode. Invalid fields produce 422. Replay, duplicate and stale writes produce 409. The service has no built-in authentication. Restrict it to an isolated deployment with a single worker and trusted operator. The dashboard polls every five seconds and displays missing data explicitly.
