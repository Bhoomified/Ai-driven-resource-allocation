# KubeCast: Uncertainty-Aware and Readiness-Adaptive Predictive Autoscaling for Kubernetes under Service-Level Constraints

## Abstract

We study delayed replica allocation on five historical Azure Functions traces. Across 900 matched simulation runs, a readiness-aware forecast controller had a mean capacity shortage rate of 2.09% in the base scenario versus 5.37% for reactive allocation. The application-level interval for the difference included zero. A guarded learned reserve reduced shortage to 0.15% while consuming more replica time. The results motivate physical validation of startup and latency assumptions.

## Motivation

A replica request changes desired state immediately. The workload cannot use the new capacity until startup completes. Predicting demand at a relevant lead time can reduce this gap, while overly conservative allocation can leave idle capacity. We examine both outcomes on identical workload timelines.

## Study

The [research questions](RESEARCH_QUESTIONS.md) and [methods](METHODOLOGY.md) define the paired study. The [results](RESULTS.md) report application means, predictive accuracy and stress scenarios. The [discussion](DISCUSSION.md) evaluates competing explanations. See the [evidence matrix](CLAIM_EVIDENCE_MATRIX.md) and [limitations](LIMITATIONS.md).

## Conclusion

The historical traces show a tradeoff between reserve and shortage. Guarded decisions merit investigation under measured startup delays, but the evidence does not establish a production latency benefit. Independent workloads and verified literature remain necessary before submission.
