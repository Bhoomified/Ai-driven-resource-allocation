# Extension follow-up

The 2021 transfer study, local service profiles, database benchmarks and targeted literature checks have now run. The following items remain open.

- Collect physical Kubernetes data on a kind-capable host. Deploy and validate predictive recommendations before enabling writes. Collect independent readiness, load and latency trajectories. The current cluster service retains its fallback.
- Verify the NASA archive, Alibaba resource trace and Chronos weights after host access changes. No Google BigQuery purchase or external cluster was started. Expand the model comparison only where appropriate.
- Run a longer saturation sweep with isolated service and database resources. Measure server CPU, memory, pool pressure, recovery and instrumentation overhead. Validate monotone capacity estimates under load.
- Test more workload families, blocked temporal sensitivity and independent applications. The current correction uses two endpoints. Weighting uses settled error only. Further work includes drift signals, switching overhead, resource-matched baselines and detailed interactive accuracy-efficiency plots.
- Complete the external comparison matrix, systematic literature review and full GPU replication. The new paper remains a draft.

The original follow-up list below is retained for context. Source metadata for the cited articles is now available.

# Outstanding validation

1. Provide a kind-capable Docker host with systemd delegation. On the cloud host kind v0.27.0 rejected rootless Docker because Delegate=yes was absent. Validate RBAC, operator dry run and patch conflicts. Profile pod capacity, startup and service time. Collect matched HPA and controlled policy runs, p50/p95/p99 latency, error rates, offered load, CPU and memory with timestamps. Confirm write access explicitly before enabling scaling.
2. After network review verify the sources in docs/research/RELATED_WORK.md. Complete the external comparison matrix and revise the manuscript. Validate pretrained model identity, then run zero-shot and fine-tuned comparisons with checkpoint recovery.
3. Pre-register thresholds using validation only. Reserve untouched applications and a separately licensed trace family. Evaluate drift adaptation, path uncertainty, horizon selection, readiness distributions, burst, failure and cooldown sensitivities. Match allocation before attributing gains to learning.
4. Extend service integration and test failover, authentication, delayed metrics, reconnect, deployment and rollback. Add production monitoring and verify complete browser flows on desktop and mobile. Preserve immutable run evidence before updating any reference export.
