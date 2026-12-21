# Selected sources reviewed during the extension

- [Kubernetes HPA](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) documents metric ratios, missing data, readiness and stabilization. The replay uses a simplified utilization proxy.
- [KEDA scaling deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/) describes event-driven scaling. KEDA was not benchmarked here.
- [Hewamalage, Ackermann and Bergmeir, Forecast evaluation for data scientists](https://pmc.ncbi.nlm.nih.gov/articles/PMC9718476/) motivates reporting temporal splits and simple baselines.
- [Gibbs and Candès, Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170) studies adaptation under distribution shifts. A rolling residual quantile by itself carries no such formal claim.
- [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815) describes the original model family. This does not verify a Chronos-Bolt implementation or its accuracy.
- [BACC](https://arxiv.org/abs/2606.20575) is discussed in the [novelty assessment](NOVELTY_VALIDATION.md).

These are targeted documentation and article metadata or abstract checks. A full systematic review remains open.
