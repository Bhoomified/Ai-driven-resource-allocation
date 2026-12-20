# Trace registry

See configs/datasets/registry.json for source URLs and results/extension/datasets.csv for per-trace fingerprints, time range, idle fraction, missing observations and percentiles.

|Source|Selection and units|Validation and access|
|---|---|---|
|Azure Functions 2019|All five original and 20 extra minute series supplied by this project. One series per application. Prior selection is inherited.|20,160 consecutive observations per application. No claim of population representativeness. Shahrad et al., USENIX ATC 2020, CC BY per repository metadata.|
|Azure Functions 2021|All 1,980,951 invocation records from revision 1. Sum invocation starts over all apps. Use floor((end_timestamp − duration)/60).|Pinned SHA-256, bounded to the published 305 MB member, 50,000 rows per parse chunk. First minute aligned to 31 January 2021. Timestamps were modified by the publisher. [Zhang et al., SOSP 2021, CC BY](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md).|
|NASA HTTP 1995|UTC minute aggregation from access lines, with error count and missing gaps.|39,531 one-minute aggregates supplied by the team. The external baseline excludes gaps.|
|Alibaba 2022|[Schema](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022) identifies 60-second resource records and separate call data.|59 node-aggregate intervals supplied by the team. See scripts/optional_traces.py for shard processing.|
|Google 2019|Optional normalized CPU or memory arrays.|No BigQuery access used. No ingestion claim.|
|Synthetic|Fixed seed, daily cycle, trend, idle, bursts, sustained overload, doubling and missing intervals.|Separate generated test fixture. Excluded from transfer scores.|
|Kubernetes|Read-only lifecycle exporter.|Separate HPA and Ridge trials on local kind. See docs/evidence/mac-comparison.json.|

The Azure years differ in application selection and aggregation. An invocation count is a demand proxy. It cannot establish HTTP traffic or latency. Every processed trace uses a typed target with its own unit. No CPU-to-request conversion is performed.
