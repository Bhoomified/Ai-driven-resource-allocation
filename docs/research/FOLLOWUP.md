# Independent transfer, overload and advisory control

The follow-up adds one new source family, a local load sweep and a Docker integration check. These three experiments answer different questions. All reported values are from [archived evidence](../../results/followup/).

## Independent load-balancer data

We used the [Numenta Anomaly Benchmark AWS CloudWatch ELB request count series](https://github.com/numenta/NAB/blob/master/data/realAWSCloudwatch/elb_request_count_8c0756.csv), April 2014. Credit Numenta and the NAB contributors. The repository contains the downloader and checksum, not a redistributed raw source. Consult the upstream terms before reuse. This external series was absent from the original evaluation. The protocol was committed at 887f447 before model scoring. The source was inspected for timing and missingness first.

The series contains 4,032 observed five-minute samples. Preserve the eight missing slots. Exclude windows touching a gap in the context, forecast path or seasonal feature. Aggregate Azure 2019 training counts in nonoverlapping five-minute bins to match the cadence. Use 30 observations of prior context and a day lag aligned to the lead. Train on the first nine days of either the original five Azure traces or the AWS trace. Days ten and eleven provide calibration and validation. Few-shot models replace the Azure offsets with one day of AWS residuals immediately before testing. Score the remaining observations, keeping target labels inside their partition. Neither the gap protocol nor the model interprets a missing interval as zero.

The neural model uses width 32 and learning rate 0.003 with the standard early stopping profile. LightGBM uses depth 5, 60 trees and learning rate 0.06. Persistence and previous-day references receive the same quantile treatment. See elb.csv for all 48 comparisons and the unadjusted persistence WAPE.

|Ten-minute neural test, 869 origins|WAPE|Central 80% coverage|
|---|---:|---:|
|Azure transfer without AWS fitting|69.22%|7.83%|
|One day of AWS residuals|67.31%|82.28%|
|Local AWS training|63.85%|80.32%|

For paired sensitivity, sample whole clock-aligned blocks with replacement 5,000 times, recomputing ratios of sums on each draw. At ten minutes, one-day calibration changed WAPE by −1.92 percentage points and coverage by +74.45 points. Four-hour blocks give descriptive intervals of −3.35 to −0.74 points and +71.03 to +77.84 points, respectively. See blocks.csv for one-, four- and twelve-hour blocks. Partial edge blocks are retained. A single trace with as few as seven blocks cannot establish population-level significance. Point errors remain high even where interval calibration recovers.

![External coverage and local throughput](../../results/followup/followup.png)

## Client and worker saturation

Five services, one and two worker processes, four load levels and five seconds per step produced 40 observations in profiles.csv. The client permits sixteen sends in flight and counts any planned dispatch delayed over 500 ms as a client drop. The preliminary unbounded client stalled and was excluded. Success fraction uses all scheduled offers. Quantiles use completed requests and include queueing from scheduled time. Worker CPU is the change in summed worker user and system CPU seconds. RSS is the sum at step end, potentially counting shared pages twice. Neither metric includes the database container.

|Scheduled requests/s|Scheduled|Dispatched|Completed|
|---:|---:|---:|---:|
|200|10,000|10,000|10,000|
|400|20,000|20,000|20,000|
|650|32,500|30,537|30,536|
|900|45,000|32,036|32,036|

Of 107,500 offers, 14,927 expired before dispatch and one dispatched request did not complete successfully. Counting all shortfalls as application failures would misidentify the bottleneck. At 900 requests/s the generator and workers share the same constrained host. Some database images were being prepared on the same host. No monotone increase from additional workers is established. The tested passing levels are short-run observations, not production limits. Startup.csv records process launch to first health response, which includes client polling and connection setup. The earlier policy study remains unchanged.

## Container integration

The four project images and Prometheus 2.55.1 ran on a private Docker network. The generator replayed the first 18 Azure app1 minutes at 0.005 scale and five seconds per step against one fixed application container with 8 ms of CPU work per request. All 641 scheduled requests returned HTTP 200. The generator recorded p95 latency of 36.1 ms. The collector delivered 17 samples to the live API. Each frame reports rates per wall-clock second and minute separately from the five-second count. Prometheus counter increases are estimates and may be fractional. Missing error series remain null. See requests.csv and observations.jsonl.

The advisory predictor fits normalized ridge regressions at leads one and five on the original five Azure applications. It uses days 1–9 for weights and days 10–11 for q90 offsets. Each recommendation uses the previous 12 consecutive offered rates. A positive residual adjustment becomes available after 30 settled two-lead errors. This short integration check generated six shadow recommendations, two for two replicas and four for three. It did not reach that adjustment threshold. The test replays the start of the trace to check plumbing only, so it is not independent predictive evidence. Fixed ready and desired state were supplied by the harness. No pod or scaling event was observed. The operator still acts only on the guarded fallback if explicitly enabled.

## Reproduction

From the repository root use the extension environment and choose fresh output directories. The AWS job is CPU-only. The sweep requires the four loopback data services in compose.research.yml. The Docker check requires Docker only and cleans up its own containers.

```sh
export KC_EXT=results/runs/external-$(date -u +%Y%m%dT%H%M%SZ)
export KC_PROFILE=standard OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m phase3.benchmarks.external
python -m phase3.benchmarks.temporal
python -m phase3.benchmarks.fit_shadow
docker compose -f compose.research.yml up -d postgres redis mongo timescale
# Wait for each database to finish initialization.
mkdir -p "$KC_EXT/sweep"
KC_EXT="$KC_EXT/sweep" KC_SWEEP=1 KC_SERVICES='compute postgres redis mongo timescale' python -c 'from phase3.capacity import asyncio,run;asyncio.run(run())'
docker compose -f compose.research.yml --profile '*' down
bash scripts/build_images.sh
bash scripts/docker_telemetry.sh
```

Set KC_BUILD_CA to the approved CA bundle when a managed proxy requires it. The build mounts this file temporarily. The figure script reads the reviewed CSVs in results/followup. New runs do not overwrite the reference measurements.
