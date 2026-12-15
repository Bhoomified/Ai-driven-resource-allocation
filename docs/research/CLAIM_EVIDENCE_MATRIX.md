# Claim checks

|Claim|Evidence under results/phase3|Scope|
|---|---|---|
|Ten-minute tree forecasts have lower mean WAPE than persistence|forecast.csv, horizon 10|Five historical applications|
|Readiness has a lower mean shortage rate than Reactive|summary.csv and effects.csv, base|Descriptive, interval spans zero|
|SafeQ uses additional reserve|runs.csv and effects.csv|Simulated pods|
|Adaptive selection beats a fixed model consistently|sequence.csv|Unsupported|
|The controller improves real tail latency|No paired cluster runs|Unverified|
