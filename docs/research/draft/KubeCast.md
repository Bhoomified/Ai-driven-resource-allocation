---
title: "KubeCast: When Does a Forecast Help Kubernetes Autoscaling?"
subtitle: "A study of transfer calibration, delayed capacity and live replica decisions"
author: "Bhoomi B · Sneha S · Sanket U"
date: "KLE Technological University · Research draft · Guide: Dheeraj Kumar"
geometry: margin=0.9in
fontsize: 11pt
colorlinks: true
---

## Abstract

A workload forecast can miss most of its nominal interval targets after transfer while its average error gives little indication of the failure. We study this discrepancy using Azure Functions traces, an independent AWS load-balancer series, 2,100 controlled simulations and a single-node Kubernetes replay. On AWS, replacing source residuals with one day of local residuals raised ten-minute coverage of a nominal 80% interval from 7.83% to 82.28%. Mean width grew from 10.23 to 139.10 requests per five-minute bin. Weighted absolute percentage error improved by only 1.92 percentage points. In simulation, an adaptive blend and a fixed forecaster produced similar shortage rates. On Kubernetes, a Ridge controller recorded 600.5 ms successful-request p95 against 795.7 ms for CPU autoscaling, with 29.2% more sampled ready replica-seconds. At the scale-up decision, observed demand alone justified the extra replica. These findings motivate auditing interval width, resource use and the exact trigger of each action before attributing a service improvement to prediction.

## 1. Introduction

An autoscaler makes a decision now about capacity that will become useful later. During that delay, new replicas can exist without serving any traffic. A predictive controller can exploit this gap only if its signal arrives early enough and actually changes the requested replica count. A retrospective forecast plot alone cannot establish either condition.

In our Kubernetes replay, the workload entered a burst at 195 seconds. At approximately 210 seconds, a learned controller requested a second replica. By the next two samples it was ready. That sequence seems to support prediction until one asks a counterfactual question: would the same controller have requested two replicas using only the latest observed request rate? For that decision the answer is yes.

We examine three questions. **RQ1** asks how local residual calibration changes error, coverage and width after workload transfer. **RQ2** asks which controller components account for simulated shortages when pods start late and capacity changes. **RQ3** asks which decisions and service outcomes can be verified on a real cluster. The three analyses use different estimands. We follow a forecast from historical evaluation to a concrete action without treating a simulator as a measurement of request latency.

The contribution is an empirical audit across these levels. We provide matched forecast origins, component ablations and a decision reconstruction. We report unsuccessful experiments and null comparisons alongside favorable results.

\newpage

## 2. Related work and scope

**Workload heterogeneity.** Shahrad et al. [1] characterize invocation frequency and variability across serverless applications and investigate keeping functions warm. Their unit of analysis matters here. A pooled invocation stream can conceal the bursts of an individual application. The 2019 application series and the 2021 aggregate [2] therefore test transfer across both time and aggregation. They do not identify a causal effect of calendar year.

**What a prediction interval promises.** Conformalized quantile regression [3] uses held-out scores to correct learned endpoints under exchangeability. Adaptive conformal inference [4] updates an error level in response to misses under distribution shift. We separate the Phase 2 adaptive update from the Phase 3 replacement of residual quantiles. The latter is a one-time fit on recent labels. Overlapping horizons, serial dependence and workload shifts preclude a direct appeal to an exchangeable finite-sample guarantee. Conditional coverage during bursts may differ sharply from average coverage.

**Baselines and representation.** Informer [5] and PatchTST [6] propose different ways to process long histories. Zeng et al. [7] show why a simple comparator can change a model ranking. Our ten-minute experiment retains persistence at the same origins as the neural model. We cite attention architectures as context and make no claim of running either named architecture here. The Chronos paper [8] motivates pretrained forecasting. Our specific checkpoint is Chronos-Bolt Small [9], whose interface supplies multiple forecast quantiles.

**Scaling with feedback.** Kubernetes HPA [10] uses a metric ratio, tolerance and stabilization rules. Missing metrics and readiness influence its actions. The simplified utilization policy in our simulator cannot reproduce every controller-manager decision. BACC [11] combines calibration and feedback to control compliance over a fixed period. That work directly limits any priority claim for combining calibration and autoscaling. Our two-endpoint correction targets demand underestimation. A shortage minute is neither a CPU-threshold violation nor a percentile-latency violation. No direct performance ranking against BACC follows.

**Evaluation design.** Following the emphasis on temporal leakage and meaningful baselines in Hewamalage et al. [12], we keep targets inside the designated split and report aggregate errors and intervals separately. The earlier project survey organized the literature around prediction, uncertainty, control and validation. We use those axes to identify three failure modes that require different tests.

| Failure mode | Observable diagnostic | Evidence needed |
|:--|:--|:--|
| Transfer produces narrow intervals | Coverage and width together | Labeled target window |
| More capacity masks policy weakness | Shortage and replica allocation | Matched demand and delays |
| A reactive rule explains an action | Threshold crossing at decision time | Logged inputs and ready replicas |

This is a focused technical review. It has no exhaustive search or study-selection claim.

\newpage

## 3. Data and evaluation protocol

**Historical traces.** We use five original and twenty additional Azure Functions 2019 applications, each containing 20,160 one-minute observations. The 2021 stream aggregates 1,980,951 invocations. We reconstruct the start minute from the end timestamp minus duration. Provider-modified timestamps and aggregation limit comparability. The independent AWS CloudWatch ELB series [13] contains 4,032 observed five-minute counts. Eight missing slots remain missing. We exclude windows that touch a gap in the context, forecast path or seasonal feature.

**Time and scale.** Days 1–9 supply training, days 10–11 validation and days 12–14 evaluation. A feature window may use prior history. Its target must belong to the current split. For Azure, direct leads are 1, 5, 10, 15 and 30 minutes. For AWS, ten minutes means two five-minute steps. Azure training counts are aggregated to the matching frequency for this transfer. We reserve the final pre-test day for the target correction. In the local condition both training and calibration use target history.

For an origin $t$, let $s_t$ be the larger of one and the mean of the latest 30 observations. We normalize the observations, their standard deviation and the previous day's value aligned to the forecast lead by $s_t$. The regression target is $y_{t+h}/s_t$. Given a fitted central predictor $f_h$, the estimated quantile is

$$
\widehat q_{t,h}(p)=s_t\max\{0, f_h(x_t)+Q_p(e_{v,h}:v\in V)\},\qquad
e_{v,h}=y_{v+h}/s_v-f_h(x_v).
$$

Here $V$ contains eligible validation origins. Moving from source to target residuals changes the median offset as well as the endpoints. A small point-error change is therefore possible even though the regression weights remain fixed.

**Model search.** Persistence, previous-day demand, mean and random forest provide reference models. LightGBM, XGBoost, CatBoost and a multilayer perceptron (MLP) each receive four search trials per Azure domain and lead. This yields 160 completed trials. The standard search fits every sixth eligible origin using normalized validation MAE and evaluates every eligible test minute. The adaptive blend updates every 30 minutes using inverse one-plus absolute errors averaged over up to 120 settled observations. Strict zero-shot rows exclude it.

**Endpoints.** WAPE is $100\sum|y-\hat y|/\sum|y|$. Coverage is the fraction of targets inside the 10th–90th percentile interval. Width is its mean upper-minus-lower difference. MAE and RMSE remain in target units. The unit of replication for the simulation comparison is a workload. Repeated seeds within a workload share the same demand path.

\newpage

## 4. Forecast results

### 4.1 What changed after the earlier KubeCast study?

On the original five applications, the Phase 2 LightGBM calibration archive gives mean coverage of 78.20% raw, 78.85% after split calibration and 79.96% under the adaptive update with gain 0.005. Raw and adaptive WAPE were 7.04% after rounding. Relative width rose from 0.228 to 0.240. This establishes a within-study reference. The Phase 3 ten-minute table uses different model fits and aggregation, so subtracting the two studies' errors would be misleading.

| Azure ten-minute WAPE | Persistence + offsets | MLP | Blend |
|:--|--:|--:|--:|
| Original five, within source | 11.60% | 9.24% | 8.68% |
| Twenty held-out applications | 18.69% | 19.75% | 24.33% |
| 2021, source residuals | 60.98% | 59.27% | — |
| 2021, one target day | 61.01% | 58.48% | 62.91% |
| 2021, local training | 61.19% | 55.31% | 56.60% |

The blend ranked first among these three on the original five but last on the held-out twenty. The target-trained MLP improved point accuracy on the aggregate. MLP interval coverage on that target went from 14.32% to 76.64% after local calibration and 81.48% after local training.

### 4.2 Independent AWS check

| Ten-minute MLP, 869 origins | WAPE | Coverage | Width (requests/bin) |
|:--|--:|--:|--:|
| Source residuals | 69.22% | 7.83% | 10.23 |
| One target day | 67.31% | 82.28% | 139.10 |
| Local training | 63.85% | 80.32% | 139.82 |

Calibration widened the mean interval by a factor of 13.6. The resulting width was close to the locally trained model's width. The gain in coverage therefore describes a large correction in uncertainty scale. Point error remained high. For LightGBM, the same intervention moved coverage from 4.49% to 83.89%, with width rising from 9.88 to 150.52.

We resampled paired clock-aligned blocks 5,000 times, recomputing ratios on each draw. With four-hour blocks, the MLP coverage change was +74.45 percentage points (descriptive 95% interval +71.03 to +77.84). The WAPE change was −1.92 points (−3.35 to −0.74), calculated before rounding. One- and twelve-hour results are archived. The longest blocks leave only seven units. This quantifies temporal sensitivity within a single trace.

![Observed coverage and mean width on the same AWS targets.](aws.png){width=82%}

\newpage

## 5. Do better forecasts reduce capacity shortages?

### 5.1 Delayed decisions

The controller observes demand and estimates usable capacity. Let $U_{t,h}$ be an upper forecast at lead $h$. An error score becomes observable only after both targets arrive:

$$
e_t=\max(y_{t+1}-U_{t,1},\ y_{t+5}-U_{t,5}),\qquad
m_t=\max(0,Q_{0.9}(e_{t-184},\ldots,e_{t-5})).
$$

We use up to 180 settled scores and set the margin to zero until 30 exist. The controller divides $\max(U_{t,1},U_{t,5})+m_t$ by estimated capacity, rounds upward and applies a current-demand floor. Only the two endpoints enter the score. A peak at minute three can escape it. We limit targets to 1–20 replicas and guard scale-in by checking readiness and stability.

The simulation rescales each workload by 1,800 divided by its training p99. We impose a 35% capacity reduction from halfway through the test until the three-quarter mark. The estimator receives lagged simulated capacity with update weight 0.1. Its access to this signal and the demand floor's access to true capacity are optimistic assumptions. Startup delays span two to five minutes. Six demand paths, five service profiles, five matched seeds and fourteen policies yield 2,100 simulation rows. Each shortage minute has demand greater than ready throughput. Allocated pod-minutes include pending replicas.

### 5.2 Component comparisons

| Controller | Minutes in shortage | Mean allocated pod-minutes |
|:--|--:|--:|
| Combined | 1.18% | 17,725 |
| Fixed LightGBM | 1.17% | 17,866 |
| Without residual correction | 1.98% | 17,289 |
| Without capacity adaptation | 3.19% | 17,073 |
| HPA proxy | 1.66% | 19,402 |
| Reactive | 5.50% | 16,908 |

The full-minus-fixed shortage difference was +0.007 percentage points. The blend improved three workloads and worsened three. After averaging services and seeds within each workload, 10,000 paired workload bootstrap draws gave a descriptive interval of −0.053 to +0.070 points. For the HPA proxy, the full-minus-proxy difference was −0.478 points (−1.685 to +0.660).

The largest apparent gains require caution. Removing adaptation raised mean shortage by about two points while reducing allocated replicas. The unadjusted paired Wilcoxon probability was 0.03125. The smallest Holm-adjusted value across 26 comparisons was 0.8125. Six workloads, some from the same period, provide little resolution for ranking policies.

\newpage

## 6. Kubernetes decision audit

We deployed an application requesting and limiting each replica to 500 millicores, with a configured 20-second startup delay. The workload used a fixed seed, 24 intervals of 15 seconds and a synthetic burst over steps 13–20. Both arms received 1,113 attempts on the same single-node kind lab. CPU HPA targeted 70% utilization. Ridge used the increments of the load generator's sent counter. Both allowed one to three replicas. A host process issued Ridge scale requests. The default in-cluster advisory operator remained separate.

Ridge fits normalized 12-sample histories from the five Azure training traces using a unit diagonal penalty and a validation 90th-percentile residual offset. It treats each compressed step as one forecast interval. The target is the ceiling of the larger of corrected upper demand and observed rate divided by 4 requests/s. Scale-in requires stable ready capacity. This shorter estimator differs from the historical ensemble. The replay is too short to activate the 30-score margin.

![The burst spans 195–315 seconds. The upper panel shows successful-request p95 per interval. The lower panel shows observed readiness.](../../evidence/mac-comparison.png){width=84%}

| Controller | HTTP 200 | Overall p95 | Peak ready | Ready replica-seconds |
|:--|--:|--:|--:|--:|
| CPU HPA | 1,112 | 795.7 ms | 1 | 360.2 |
| Ridge | 1,113 | 600.5 ms | 2 | 465.4 |

Overall p95 uses the nearest rank among successful requests. Replica-seconds use left-endpoint integration over 25 samples per arm. Ridge recorded 24.5% lower p95 and 29.2% more ready replica-seconds. Before the burst, with one replica each, p95 already differed (778.4 vs 225.0 ms, 385 attempts each). During the burst it was 841.3 vs 747.2 ms (640 attempts each). The pre-existing gap undermines causal attribution.

At 210.36 seconds the observed rate was 83/15 = 5.53 requests/s. The two upper forecasts were 5.28 and 5.05. Either signal justified two replicas. Scale-out followed burst onset. The trace establishes live actuation and recovery, with no evidence here of preemptive scale-out.

\newpage

## 7. Additional checks and limitations

**Matched foundation-model comparison.** The zero-shot notebook sampled 72 hourly origins from the held-out period of Azure application 1. We checked each target against the raw minute ten steps later. Chronos-Bolt Small achieved MAE 665.26 requests versus 720.94 for persistence. RMSE reversed the ranking, at 1,034.42 versus 1,009.73. Squaring errors gives large misses more influence. These results support retaining both diagnostics. The separate 20-epoch GRU checkpoint reports normalized validation MAE 0.09584. It has no comparable held-out score in that training run.

**External checks.** We regularized two uploaded minute aggregates to a one-minute index and reserved the final fifth of elapsed time. At each target we compared the last observation with the preceding five-minute mean on identical complete windows. We did not interpolate missing minutes.

| Source and target | Observed rows | Test windows | Last-value MAE | Mean-of-five MAE |
|:--|--:|--:|--:|--:|
| NASA July 1995, requests | 39,531 | 7,862 | 12.487 | 11.028 |
| Alibaba 2022, mean CPU fraction | 59 | 12 | 0.001657 | 0.001389 |

NASA [14] contained 162 missing slots between the first and last observed minute. Alibaba [15] covers only the first hour of one node archive. Its changing population of observed nodes and twelve eligible targets make it a preprocessing check. These comparisons neither train a cross-domain model nor convert CPU into request demand.

**Instrumentation.** We benchmarked SQLite, DuckDB, PostgreSQL, TimescaleDB and InfluxDB with 1,200 records per engine. We timed 100 individual writes, ten batches of 100 and 40 checked reads scheduled alongside 100 more inserts. Batch rates ranged from about 1,094 to 55,958 records/s. Defaults, transaction boundaries and omitted server-side resource use limit generalization. We use these measurements to document the observation pipeline. They do not determine production database choice.

**Selection and operational failures.** A heavier advisory run completed 1,467 of 2,948 attempts with HTTP 200 and yielded no contiguous forecast window. A lighter replay completed 590 of 590. The first live Ridge attempt lost API connectivity. The completed pair reuses the earlier HPA arm from a separate session. Single-host contention, different signal choices, warm-up and session order can all influence latency. Treating individual requests as independent controller replications would understate uncertainty.

## 8. Conclusion

Target residuals restored coverage largely through wider intervals. Fixed and blended forecasts delivered similar simulated shortages. The live audit exposed an action explainable by measured demand alone. The next decisive experiment is a randomized, repeated comparison against the same rate floor with forecasts disabled, matched for ready replica-seconds and varied startup delay. Record the first action relative to burst onset and count decisions that change when the forecast is removed.

\newpage

## References

1. M. Shahrad et al. [Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a Large Cloud Provider](https://arxiv.org/abs/2003.03423). USENIX ATC, 2020.
2. Microsoft. [Azure Functions invocation trace and provenance](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md). Microsoft Azure Public Dataset, 2021.
3. Y. Romano, E. Patterson and E. Candès. [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222). NeurIPS, 2019.
4. I. Gibbs and E. Candès. [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170). NeurIPS, 2021.
5. H. Zhou et al. [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436). AAAI, 2021.
6. Y. Nie et al. [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). ICLR, 2023.
7. A. Zeng et al. [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504). AAAI, 2023.
8. A. F. Ansari et al. [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815). Transactions on Machine Learning Research, 2024.
9. Amazon Science. [Chronos-Bolt Small model card](https://huggingface.co/amazon/chronos-bolt-small).
10. Kubernetes authors. [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/). Kubernetes documentation.
11. F. Liu, B. Farkiani, G. Li and P. Crowley. [BACC: Budget-Aware Calibration and Control for Horizontal Autoscaling](https://arxiv.org/abs/2606.20575). Preprint, 2026.
12. H. Hewamalage, K. Ackermann and C. Bergmeir. [Forecast evaluation for data scientists: common pitfalls and best practices](https://doi.org/10.1007/s10618-022-00894-5). Data Mining and Knowledge Discovery, 2023.
13. Numenta and contributors. [NAB AWS CloudWatch ELB request counts](https://github.com/numenta/NAB/blob/master/data/realAWSCloudwatch/elb_request_count_8c0756.csv).
14. NASA Kennedy Space Center. [July 1995 HTTP access log](https://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html). Internet Traffic Archive.
15. Alibaba. [Microservices trace, 2022](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022). NodeMetricsUpdate, shard 0.

## Reproducibility note

The companion repository records the raw aggregate tables and protocols. Phase 2 supplies the calibration reference. The extension directory contains trials, transfer, policies and paired effects. The follow-up directory contains AWS scores and block sensitivity. The evidence directory contains the matched Chronos export, the two Mac summaries and external verification statistics. The comparison archive is fingerprinted for audit. No claim is made about an unobserved production fleet.
