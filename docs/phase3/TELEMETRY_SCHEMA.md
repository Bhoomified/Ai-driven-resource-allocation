# Telemetry and architecture

Prometheus scrapes the demo app. The operator reads counter increases and deployment status, then sends completed (estimated count), seconds (5–300), timestamp (Unix seconds of the oldest source sample), ready, current (spec replicas) and dry_run. Frames add source, rps, rpm, desired and controller. RPM equals 60 times completed divided by seconds. An increase estimate can be fractional. Completed work excludes demand lost before the handler. Desired is a recommendation, not a patch receipt.

The live fallback divides the recent peak rate by capacity per second, bounds recommendations and delays downscaling. Configured capacity is per 15 seconds. Simulated results and trace forecasts are embedded separately in HTML. Offline decisions never call Kubernetes.
