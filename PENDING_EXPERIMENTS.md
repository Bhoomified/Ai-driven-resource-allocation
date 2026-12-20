# Current validation gaps

The [AWS and Docker follow-up](docs/research/FOLLOWUP.md) covers an independent source, blocked temporal sensitivity, an extended dispatch-limited load sweep and a predictive advisory path. The phase remains open for the following work.

- **Kubernetes** has a [completed separate-session comparison](MAC_VALIDATION.md#completed-mac-comparison-on-20-december-2026). Repeat with reversed order and a rate-only control before attributing improvements to forecasting. The default operator remains in dry run.
- **External artifacts** still require runtime access to ita.ee.lbl.gov, aliopentrace.oss-cn-beijing.aliyuncs.com and us.aws.cdn.hf.co. The approved host list on the running machine did not include the pending draft additions. NASA, Alibaba and Chronos scores are absent. No GPU was visible. The optional GPU notebook has only been tested on CPU.
- **Capacity and operations** need long isolated tests with database process instrumentation, resource limits and connection pool measurements. The generator saturated in short runs. A single-host service profile cannot identify a production pod limit.
- **Research scope** includes external replication on more traces, resource-matched policy comparisons, systematic literature review, and further model comparisons. Dashboard efficiency plots and adaptive switching based on drift remain partial. There is no production release or PR.
