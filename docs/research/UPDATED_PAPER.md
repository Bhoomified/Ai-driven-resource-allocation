# Forecast transfer and delayed capacity control across Azure Functions traces

## Abstract

We evaluated minute-level invocation forecasting on 25 Azure Functions 2019 traces and an aggregate of 1,980,951 invocations from 2021. A residual-calibrated neural regressor achieved ten-minute WAPE of 59.27% under zero-shot transfer and 55.31% after target training. Transfer affected interval reliability more than those point estimates suggest. In separate simulations using local service profiles, a controller combining multiple forecasts, two-lead calibration and delayed capacity feedback had 1.18% shortage minutes. A fixed-model variant had 1.17%. The study does not demonstrate a reliable benefit from model blending or a measured Kubernetes latency improvement.

## Question and design

Can a forecaster trained on one population generalize to another, and which parts of a predictive controller account for differences in resource use? We separate forecast transfer, local measurements and counterfactual scaling. [Source definitions](DATASET_REGISTRY.md), [transfer rules](CROSS_DATASET_PROTOCOL.md) and [model optimization](MODEL_OPTIMISATION_REPORT.md) specify the inputs. [Related work](RELATED_WORK.md) includes a closely related budget-aware controller.

For each workload, reserve days 1–9 for training, 10–11 for validation and 12–14 for historical replay. Fit direct forecasts at 1, 5, 10, 15 and 30 minutes. Evaluate only origins with targets inside the evaluation interval. Calibrate point forecasts using six validation residual quantiles. At each lead, the online ensemble averages forecasts with weights inversely proportional to one plus recent resolved median error. Strict zero-shot scores exclude this update.

## Forecast results

|Ten-minute evaluation|Persistence with residual offsets|Neural network|Adaptive blend|
|---|---:|---:|---:|
|2019 original five|11.60%|9.24%|8.68%|
|2019 held-out twenty|18.69%|19.75%|24.33%|
|2021 zero-shot|60.98%|59.27%|Excluded|
|2021 one-day recalibration|61.01%|58.48%|62.91%|
|2021 local training|61.19%|55.31%|56.60%|

The neural central interval covered 14.32% of targets during zero-shot transfer. Recalibration using one day increased coverage to 76.64%. Local training reached 81.48%. The large gap cautions against using transferred intervals directly to set capacity. The difference between datasets combines collection year, aggregation and workload composition.

![Forecast transfer](../../results/extension/transfer.png)

## Capacity and decision rule

Local [HTTP measurements](SERVICE_CAPACITY_REPORT.md) used one or two worker processes per service and a fixed backend. A separate [storage benchmark](DATABASE_BENCHMARK_REPORT.md) measured ingestion and checked range reads. Neither experiment ran inside Kubernetes.

For the simulation, multiply each trace by 1,800 divided by its training p99 to construct a common stress scale in requests per second. This synthetic mapping does not preserve historical HTTP intensity. Use the service proxy C from local profiling. Reduce simulated capacity by 35% from halfway through the test until the three-quarter point. The capacity estimator receives the previous simulated capacity and updates with weight 0.1. This is an optimistic measurement assumption. A demand floor also observes current load in true capacity units, including for the ablations.

At origin t, let U be the larger of the one- and five-minute upper forecasts. Retain signed errors equal to the maximum of actual minus upper forecast at those two endpoints. Delay feedback five minutes and compute the nonnegative part of the empirical 90th percentile of the last 180 settled scores after at least 30 scores. Add this adjustment to U. Divide the scaled result by estimated capacity and round up. Enforce current demand, hard bounds of 1–20 and guarded one-replica decreases after five stable decisions. The correction covers two sampled endpoints and does not characterize an entire trajectory. Delay is uniformly sampled from 2–5 minutes per event. Q tables were trained at a common 400 requests/s reference with 2–3 minute delays.

## Scaling results

Cross six demand series with five service profiles, five matched delay seeds and fourteen policies. Count shortages when offered work exceeds simulated ready throughput. Count all ready and pending replicas as allocated. The Oracle reference sees the five-minute target only.

|Variant|Mean shortage minutes|Mean pod-minutes|
|---|---:|---:|
|Combined|1.18%|17,725|
|Fixed model|1.17%|17,866|
|Without residual correction|1.98%|17,289|
|Without capacity adaptation|3.19%|17,073|
|Readiness rule with five-minute tree forecast|4.37%|16,581|
|HPA proxy|1.66%|19,402|
|Reactive|5.50%|16,908|

![Simulation results](../../results/extension/policies.png)

Average services and seeds within each workload before resampling six whole workloads in 10,000 paired bootstrap draws. Combined minus Reactive averaged −4.32 percentage points with a descriptive 95% interval of −10.90 to +0.12. Combined minus Readiness averaged −3.19 points and +1,144 pod-minutes. The latter comparison changes both forecast and controller. Apply paired Wilcoxon tests and Holm correction over 26 comparisons. The minimum adjusted p-value was 0.8125. These exploratory workload blocks may still share temporal structure and are not independent datasets.

## External replication and system checks

On a separate AWS load-balancer series from the Numenta Anomaly Benchmark, the neural model's ten-minute central interval covered 7.83% of 869 observations under transfer from Azure. Target recalibration raised coverage to 82.28%. WAPE changed from 69.22% to 67.31%, compared with 63.85% for local training. These forecasts use five-minute bins and 30 observations of context. We report them separately from the minute-resolution Azure results.

An overload sweep found that most missing completions arose before dispatch. A separate fixed-worker Docker run served 641 requests with p95 client latency of 36.1 ms. The two-lead shadow policy made recommendations only. The [follow-up methods and intervals](FOLLOWUP.md) document the source, exclusions, paired time blocks and experimental boundaries.

## Interpretation

The main finding is a transfer calibration failure and a substantial recovery after a short adaptation interval. The scaling study shows resource tradeoffs under modeled capacity loss. It cannot justify a universal policy ranking. In particular, the blend did not consistently improve held-out accuracy. No service exceeded the largest offered rate in the short profiling sweep. [Live validation](LIVE_CLUSTER_EVALUATION.md), [novelty limitations](NOVELTY_VALIDATION.md) and the [claim matrix](CLAIM_EVIDENCE_MATRIX.md) bound the conclusions. The [reproduction guide](RESEARCH_REPRODUCIBILITY_GUIDE.md) points to the archived observations.
