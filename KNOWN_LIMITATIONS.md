# Extension scope

See [the extension study](docs/research/draft/KubeCast.md) and [remaining work](PENDING_EXPERIMENTS.md). The following limitations describe the earlier baseline. The updated work includes CPU checkpoint resumption, a second dataset, additional dashboard pages and targeted source verification.

# Evidence boundaries

- The audit was targeted. Historical paths remain for research provenance. Prior results are excluded from new comparisons. Data selection in earlier phases and prior test inspection limit generalization.
- Capacity is a normalized throughput assumption. The simulator omits queue dynamics, service-time distributions, termination grace, failures and measured latency percentiles. Startup delay is sampled per scaling event. Budget is a feedback rule without a formal SLO guarantee. No joint trajectory guarantee is available.
- The replay is a fixed export. It does not recompute decisions on interactive settings changes. The live API implements a conservative recent-peak fallback and polling. It has no production authentication, persistent telemetry, WebSocket recovery, online model promotion or verified predictive cluster loop.
- Live telemetry does not yet separate all generated, accepted, completed, success and failed requests. CPU, memory, latency, actual startup distributions and drift alarms are incomplete. No real Kubernetes result was collected. Dry run is the default.
- Model and controller ablations are partial. The shift test intentionally uses stale forecasts. Sequence transfer on app 4 is separate from per-app tree training. No independent new dataset, formal multiple-testing correction, complete efficiency profile or external novelty verification is available.
- The frontend uses native HTML, CSS, JavaScript and SVG. Views provide core results and controls. Full model cards, editable experiment workflows, all requested exports, detailed drift diagnostics and comprehensive accessibility and responsive testing remain open.
- Notebooks share repository code. No Colab GPU session, resumable fine-tuning, pretrained Chronos run, production registry or rollback validation was performed. Reference artifacts include the dashboard and tables. Full checkpoints remain local or regenerable.
