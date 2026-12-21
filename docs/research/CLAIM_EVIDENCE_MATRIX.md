# Claim checks

|Claim|Evidence under results/phase3|Scope|
|---|---|---|
|Ten-minute tree forecasts have lower mean WAPE than persistence|forecast.csv, horizon 10|Five historical applications|
|Readiness has a lower mean shortage rate than Reactive|summary.csv and effects.csv, base|Descriptive, interval spans zero|
|SafeQ uses additional reserve|runs.csv and effects.csv|Simulated pods|
|Adaptive selection beats a fixed model consistently|sequence.csv|Unsupported|
|The controller improves real tail latency|Separate sessions with pre-burst differences|Unverified|

## Extension evidence

|Statement|Files under results/extension|Scope|
|---|---|---|
|Transfer calibration improves after one day|transfer.csv, models.csv|Single 2021 aggregate, point-model residuals|
|Model tuning executed|trials.csv, curves.csv|160 trials, standard CPU profile|
|Five storage engines accepted identical rows|database_benchmarks.csv, ingestion_latency.csv, query_latency.csv|Local short test, client reconnection|
|Five service profiles passed 400 requests/s|profiles.csv, capacity.csv|Two-second steps, no saturation estimate|
|Combined controller improves every workload|policies.csv, paired.csv|Unsupported|
|Combined controller improves Kubernetes latency|Only Ridge ran against HPA|Unsupported|
