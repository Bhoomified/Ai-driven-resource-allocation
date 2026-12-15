# Current validation gaps

The [AWS and Docker follow-up](docs/research/FOLLOWUP.md) covers an independent source, blocked temporal sensitivity, an extended dispatch-limited load sweep and a predictive advisory path. The phase remains open for the following work.

- **Kubernetes** requires a kind-capable host. Rootless Docker reported no cgroup driver and kind rejected creation because systemd delegation was unavailable. Measure real pod readiness, applied actions, HPA comparisons and service latency before making cluster claims. The operator remains in dry run.
- **External artifacts** still require runtime access to ita.ee.lbl.gov, aliopentrace.oss-cn-beijing.aliyuncs.com and us.aws.cdn.hf.co. The approved host list on the running machine did not include the pending draft additions. NASA, Alibaba and Chronos scores are absent. No GPU was visible. The optional GPU notebook has only been tested on CPU.
- **Capacity and operations** need long isolated tests with database process instrumentation, resource limits and connection pool measurements. The generator saturated in short runs. A single-host service profile cannot identify a production pod limit.
- **Research scope** includes external replication on more traces, resource-matched policy comparisons, systematic literature review, and further model comparisons. Dashboard efficiency plots and adaptive switching based on drift remain partial. There is no production release or PR.
