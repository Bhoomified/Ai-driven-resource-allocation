# Current validation gaps

The [AWS and Docker follow-up](docs/research/FOLLOWUP.md) covers an independent source, blocked temporal sensitivity, an extended dispatch-limited load sweep and a predictive advisory path. The phase remains open for the following work.

- **Kubernetes** has a [completed separate-session comparison](MAC_VALIDATION.md#completed-mac-comparison-on-20-december-2026). Repeat with reversed order and a rate-only control before attributing improvements to forecasting. The default operator remains in dry run.
- **External checks** now include [NASA and Alibaba one-minute baselines and matched Chronos forecasts](docs/evidence/paper-checks.json). The 59-interval Alibaba sample requires longer follow-up. The GRU checkpoint is validation-only.
- **Capacity and operations** need long isolated tests with database process instrumentation, resource limits and connection pool measurements. The generator saturated in short runs. A single-host service profile cannot identify a production pod limit.
- **Research scope** includes external replication on more traces, resource-matched policy comparisons, systematic literature review, and further model comparisons. Dashboard efficiency plots and adaptive switching based on drift remain partial. Production reliability remains untested.
